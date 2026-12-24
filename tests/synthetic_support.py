"""Ruční fixture F pro společný generátor syntetického MIMIC."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Final, cast

from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.icd import IcdVersion
from mediparse.domain.language import Language
from mediparse.domain.section_headers import LexiconSection, SectionLexicon
from mediparse.domain.sex import Sex
from mediparse.infrastructure.diagnosis_candidates_file import load_diagnosis_codes
from mediparse.infrastructure.mimic_inventory import read_manifest
from mediparse.infrastructure.section_lexicon_config import load_section_lexicon
from mediparse.synthetic.domain.corpus_tables import corpus_tables
from mediparse.synthetic.domain.mentions import Mention, MentionStatus
from mediparse.synthetic.domain.note_plan import NotePlan
from mediparse.synthetic.domain.synthetic_bhc import bhc_rows
from mediparse.synthetic.domain.synthetic_mimic import input_notes, synthetic_mimic_rows
from mediparse.synthetic.entrypoints.synthetic_mimic import SyntheticMimicPaths
from mediparse.synthetic.infrastructure.plans_file import PlansFile
from mediparse.synthetic.infrastructure.synthetic_corpus import CorpusDirectory
from tests.support import (
    REPOSITORY_CORPUS,
    REPOSITORY_DIAGNOSIS_CANDIDATES,
    REPOSITORY_MIMIC_MANIFEST,
    REPOSITORY_PLANS,
    REPOSITORY_SECTION_HEADERS,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from mediparse.domain.icd import DiagnosisCodes
    from mediparse.domain.input_note import InputNote

PREFIX: Final = "eda-sentinel"
_TOKEN_STEM: Final = "".join(character for character in PREFIX if character.isalpha())
TOKEN_PATTERN: Final = re.compile(rf"\b{re.escape(_TOKEN_STEM)}[a-z]+\b")
_SECTION_TOKEN_PATTERN: Final = re.compile(
    rf" {TOKEN_PATTERN.pattern}(?=\r?$)", flags=re.MULTILINE
)
NEGATED_FIXTURE_NOTES: Final = 15

TEXT: Final = """Name: ___
Chief Complaint:
Cough.

Brief Hospital Course:
Patient   improved.
Started insulin.

Medications on Admission:
Aspirin.
Metformin.

Discharge Diagnosis:
Diabetes.
"""
LEXICON: Final = SectionLexicon(
    min_normalized_chars=3,
    sections={
        "chief_complaint": LexiconSection(
            label_cs="Obtíže", synonyms=("Chief Complaint",)
        ),
        "hospital_course": LexiconSection(
            label_cs="Průběh", synonyms=("Brief Hospital Course",)
        ),
        "medications_on_admission": LexiconSection(
            label_cs="Léky", synonyms=("Medications on Admission",)
        ),
        "discharge_diagnosis": LexiconSection(
            label_cs="Diagnóza", synonyms=("Discharge Diagnosis",), diagnostic=True
        ),
    },
    preamble=("Name",),
)


def _plan(
    note_id: str,
    subject: int,
    sex: Sex,
    labels: tuple[Diagnosis, ...],
    sections: tuple[str, ...],
) -> NotePlan:
    return NotePlan(
        note_id=note_id,
        subject_id=subject,
        sex=sex,
        labels=labels,
        sections=sections,
        age_marker=False,
        subheadings=(),
        section_words={},
        narrative_deid=0,
        mentions=(),
    )


PLANS: Final = (
    _plan(
        "90000001-DS-1",
        90000001,
        Sex.FEMALE,
        (Diagnosis.DIABETES,),
        tuple(LEXICON.sections),
    ),
    _plan(
        "90000001-DS-2",
        90000001,
        Sex.FEMALE,
        (),
        ("chief_complaint", "discharge_diagnosis"),
    ),
    _plan(
        "90000002-DS-1",
        90000002,
        Sex.MALE,
        (Diagnosis.COPD, Diagnosis.DIABETES),
        tuple(LEXICON.sections),
    ),
)
NOTES: Final = input_notes(
    PLANS,
    {
        p.note_id: TEXT
        if "hospital_course" in p.sections
        else "Chief Complaint:\nCough.\n\nDischarge Diagnosis:\nNone.\n"
        for p in PLANS
    },
    Language.EN,
)


def with_coverage_groups(
    plans: tuple[NotePlan, ...], notes: tuple[InputNote, ...]
) -> tuple[tuple[NotePlan, ...], tuple[InputNote, ...]]:
    """Doplní ruční fixture o 15 negovaných a 15 nezmíněných pneumonií.

    Returns:
        Rozšířené plány a zprávy téhož prvního pacienta bez dalších targetů BHC.
    """
    extra = tuple(
        plans[0].model_copy(
            update={
                "note_id": f"{plans[0].subject_id}-DS-{100 + index}",
                "labels": (),
                "sections": ("chief_complaint",),
                "mentions": (
                    Mention(
                        diagnosis=Diagnosis.PNEUMONIA,
                        status=MentionStatus.NEGATED,
                        sections=("chief_complaint",),
                    ),
                )
                if index < NEGATED_FIXTURE_NOTES
                else (),
            }
        )
        for index in range(30)
    )
    texts = {
        p.note_id: "Chief Complaint:\nNo pneumonia.\n"
        if p.mentions
        else "Chief Complaint:\nCough.\n"
        for p in extra
    }
    return (*plans, *extra), (*notes, *input_notes(extra, texts, Language.EN))


EDA_PLANS, EDA_NOTES = with_coverage_groups(PLANS, NOTES)


def remove_section_tokens(text: str) -> str:
    """Odstraní tokeny připojené mezerou na konci řádků.

    Returns:
        Text se zachovanými konci řádků, hlavičkami a ostatními slovy.
    """
    return _SECTION_TOKEN_PATTERN.sub("", text)


def corpus_tables_of(
    plans: Sequence[NotePlan], notes: Sequence[InputNote], codes: DiagnosisCodes
) -> dict[str, list[dict[str, str]]]:
    """Připraví vstupní řádky pro korpusovou vrstvu.

    Returns:
        Tabulky EDA nad zprávami fixture.
    """
    source = mimic_rows_of(notes, codes)
    return corpus_tables(plans, source["discharge"], source["diagnoses_icd"], codes)


def repository_source() -> tuple[tuple[NotePlan, ...], dict[str, list[dict[str, str]]]]:
    """Načte plány a vstupní řádky zveřejněného syntetického korpusu.

    Returns:
        Plány a tabulky discharge a diagnoses_icd bez doplnění EDA.
    """
    plans = PlansFile(REPOSITORY_PLANS).load()
    notes = input_notes(
        plans, CorpusDirectory(REPOSITORY_CORPUS).notes(Language.EN), Language.EN
    )
    codes = load_diagnosis_codes(REPOSITORY_DIAGNOSIS_CANDIDATES)
    return plans, mimic_rows_of(notes, codes)


def repository_tables() -> dict[str, list[dict[str, str]]]:
    """Doplní korpusové tabulky repozitáře o fakta EDA a target BHC.

    Returns:
        Tabulky korpusové vrstvy bez kanárku.
    """
    plans, source = repository_source()
    codes = load_diagnosis_codes(REPOSITORY_DIAGNOSIS_CANDIDATES)
    tables = corpus_tables(plans, source["discharge"], source["diagnoses_icd"], codes)
    tables["mimic-iv-bhc"] = bhc_rows(
        plans, tables["discharge"], load_section_lexicon(REPOSITORY_SECTION_HEADERS)
    )
    return tables


def mimic_rows_of(
    notes: Sequence[InputNote], codes: DiagnosisCodes
) -> dict[str, list[dict[str, str]]]:
    """Připraví vstupní tabulky zpráv podle manifestu repozitáře.

    Returns:
        Řádky discharge a diagnoses_icd bez doplnění EDA.
    """
    tables = synthetic_mimic_rows(
        notes, codes, read_manifest(REPOSITORY_MIMIC_MANIFEST)
    )
    # Tyto dvě tabulky generátor kontroluje bez doplňování prázdných buněk.
    return cast(
        "dict[str, list[dict[str, str]]]",
        {name: tables[name] for name in ("discharge", "diagnoses_icd")},
    )


def half_era_notes() -> tuple[list[dict[str, str]], dict[int, IcdVersion]]:
    """Připraví 400 zpráv s polovinou pacientů v každé éře.

    Returns:
        Zprávy a verze ICD jejich pacientů.
    """
    return (
        [
            {"note_id": f"n{k:03}", "subject_id": str(k), "hadm_id": str(k)}
            for k in range(400)
        ],
        {k: IcdVersion.NINE if k < 200 else IcdVersion.TEN for k in range(400)},
    )


def synthetic_mimic_paths(tables: Path, artifacts: Path) -> SyntheticMimicPaths:
    """Připraví cesty syntetického exportu s výchozími vstupy repozitáře.

    Returns:
        Cesty vstupů a tabulek v zadaných adresářích.
    """
    return SyntheticMimicPaths(
        plans=REPOSITORY_PLANS,
        corpus=REPOSITORY_CORPUS,
        candidates=REPOSITORY_DIAGNOSIS_CANDIDATES,
        manifest=REPOSITORY_MIMIC_MANIFEST,
        discharge=tables / "discharge.parquet",
        diagnoses=tables / "diagnoses_icd.parquet",
        procedures=tables / "procedures_icd.parquet",
        prescriptions=tables / "prescriptions.parquet",
        patients=tables / "patients.parquet",
        artifacts=artifacts,
    )
