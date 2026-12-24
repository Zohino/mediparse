"""Sdílené fixtures testů: syntetický korpus, referenční soubory MIMIC-IV-Note a config tabulek."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
import shutil
import sys
from dataclasses import dataclass
from importlib.machinery import ModuleSpec
from multiprocessing import active_children
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, Final
from zipfile import ZipFile

import pytest
from hypothesis import settings
from joblib.externals.loky import get_reusable_executor

from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.sex import Sex
from mediparse.entrypoints import cohort
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.infrastructure.gazetteer_file import load_gazetteer
from mediparse.infrastructure.morphodita_model import MorphoditaModel
from mediparse.synthetic.domain.mentions import Mention, MentionStatus
from mediparse.synthetic.domain.note_plan import NotePlan
from mediparse.synthetic.entrypoints import (
    corpus_audit,
    corpus_provenance,
    synthetic_mimic,
)
from mediparse.synthetic.infrastructure.mimic_reference import MimicReference
from mediparse.synthetic.infrastructure.plans_file import PlansFile
from mediparse.synthetic.infrastructure.sampler_config import load_sampler_config
from mediparse.synthetic.infrastructure.verbalization_template import (
    load_verbalization_template,
)
from tests.reference_support import reference_rules
from tests.support import (
    COMMIT,
    GENERATION_ARGS,
    REPOSITORY_CONFIG,
    REPOSITORY_CORPUS,
    REPOSITORY_DIAGNOSIS_CANDIDATES,
    REPOSITORY_EXTRACTION_TERMS,
    REPOSITORY_INPUT_CORPUS,
    REPOSITORY_MIMIC_MANIFEST,
    REPOSITORY_PLANS,
    REPOSITORY_TEMPLATE,
    TRANSLATION,
    fixed_revision,
    load_script,
    write_czech,
)

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence
    from pathlib import Path

    from mediparse.domain.extraction_reference import ReferenceRules
    from mediparse.domain.gazetteer import Gazetteer
    from mediparse.synthetic.domain.synthetic_plan import SamplerConfig

# Limit 200 ms měří vytížení stroje, ne správnost; profil ci zůstává beze změny.
settings.register_profile("default", settings.get_profile("default"), deadline=None)

type Rows = Sequence[tuple[str, str]]


HEADER: Final = (
    "note_id",
    "subject_id",
    "hadm_id",
    "note_type",
    "note_seq",
    "charttime",
    "storetime",
    "text",
)
RADIOLOGY_ROWS: Final = (("10000033", "an unrelated radiology report"),)
HOSP: Final = {
    "url": "https://physionet.org/files/mimiciv/3.1/hosp/admissions.csv.gz",
    "sha256": "f" * 64,
}


_PLAN: Final = NotePlan(
    note_id="90000001-DS-1",
    subject_id=90000001,
    labels=(Diagnosis.CKD,),
    sex=Sex.FEMALE,
    age_marker=True,
    sections=(
        "allergies",
        "chief_complaint",
        "history_of_present_illness",
        "past_medical_history",
        "social_history",
        "discharge_disposition",
        "discharge_diagnosis",
        "followup_instructions",
    ),
    subheadings=("Facility",),
    section_words={"history_of_present_illness": 28},
    narrative_deid=1,
    mentions=(
        Mention(
            diagnosis=Diagnosis.CKD,
            status=MentionStatus.AFFIRMED,
            sections=("past_medical_history", "discharge_diagnosis"),
        ),
    ),
)
_NOTE: Final = """\
Name: ___  Unit No: ___
Admission Date: ___  Discharge Date: ___
Date of Birth: ___  Sex: F
Service: MEDICINE  Attending: ___

Allergies:
No Known Allergies / Adverse Drug Reactions

Chief Complaint:
Fatigue

History of Present Illness:
Ms. ___ is a ___ year old woman who presented with two days of fatigue and poor
oral intake. She was given intravenous fluids in the emergency department.

Past Medical History:
Chronic kidney disease, stage 3

Social History:
___

Discharge Disposition:
Home With Service
Facility:
___

Discharge Diagnosis:
Chronic kidney disease, dehydration

Followup Instructions:
___
"""


@dataclass(frozen=True)
class PlannedNote:
    """Plán syntetické zprávy a text, který ho přesně dodržuje."""

    plan: NotePlan
    text: str


@dataclass(frozen=True)
class AuditFiles:
    """Korpus, reference a config tabulek pro audit a bránu v dočasném adresáři testu."""

    root: Path

    @property
    def tables(self) -> Path:
        """Config tabulek MIMIC, do kterého se reference připínají."""
        return self.root / "mimic_tables.json"

    def corpus(
        self, notes: Mapping[str, str], czech: Mapping[str, str] | None = None
    ) -> Path:
        """Zapíše zprávy korpusu do repozitáře.

        Returns:
            Kořen korpusu uvnitř repozitáře.
        """
        repository = self.root / "repo"
        (repository / ".git").mkdir(parents=True, exist_ok=True)
        root = repository / "resources" / "synthetic"
        for name, text in notes.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        if czech is not None:
            write_czech(root, czech)
        return root

    def reference(self, name: str, rows: Rows) -> Path:
        """Zapíše referenční soubor ve tvaru tabulky MIMIC-IV-Note.

        Returns:
            Cesta k souboru ``.csv.gz``.
        """
        path = self.root / name
        with gzip.open(path, mode="wt", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(HEADER)
            writer.writerows(
                [f"{subject}-DS-1", subject, "1", "DS", "1", "", "", text]
                for subject, text in rows
            )
        return path

    def pin(self, references: Sequence[Path]) -> Path:
        """Zapíše config, který připíná otisky referencí; tabulka hosp do reference nepatří.

        Returns:
            Cesta ke configu tabulek.
        """
        entries = [
            {
                "url": f"https://physionet.org/files/mimic-iv-note/2.2/note/{path.name}",
                "sha256": MimicReference(path).sha256(),
            }
            for path in references
        ]
        entries.append(HOSP)
        self.tables.write_text(json.dumps({"mimic_tables": entries}), encoding="utf-8")
        return self.tables

    def pinned_references(self, rows: Rows) -> tuple[Path, Path]:
        """Discharge se zadanými řádky a neutrální radiology, obě připnuté v configu.

        Returns:
            Cesty k discharge a radiology.
        """
        references = (
            self.reference("discharge.csv.gz", rows),
            self.reference("radiology.csv.gz", RADIOLOGY_ROWS),
        )
        self.pin(references)
        return references

    def audited_corpus(
        self, notes: Mapping[str, str], czech: Mapping[str, str] | None = None
    ) -> Path:
        """Zapíše korpus a projde ho čistým auditem proti připnuté referenci.

        Returns:
            Kořen korpusu se záznamem auditu.
        """
        root = self.corpus(notes, czech)
        references = self.pinned_references([("10000032", "a reference text")])
        argv = self.audit_argv(root, references, self.root / "report.json")
        assert corpus_audit.run(argv, {}) == ExitCode.OK
        return root

    def released_corpus(
        self, notes: Mapping[str, str], czech: Mapping[str, str] | None = None
    ) -> Path:
        """Zapíše korpus, projde ho čistým auditem a zapíše k němu provenance.

        Returns:
            Kořen korpusu, který smí do repozitáře.
        """
        root = self.audited_corpus(notes, czech)
        assert corpus_provenance.run(self.provenance_argv(root)) == ExitCode.OK
        return root

    def provenance_argv(self, corpus: Path, **overrides: str) -> list[str]:
        """Argumenty provenance korpusu s configem, šablonou a plány z repa.

        Returns:
            Argumenty vstupního bodu provenance; ``overrides`` nahradí údaje o generování.
        """
        generation = GENERATION_ARGS | overrides
        return [
            *(f"--{name}={value}" for name, value in generation.items()),
            f"--root={self.repository_sources(corpus)}",
        ]

    def repository_sources(self, corpus: Path) -> Path:
        """Připraví konvenční vstupy příkazů pod společným kořenem.

        Returns:
            Kořen repozitáře syntetického korpusu.
        """
        repository = corpus.parent.parent
        sources = {
            "config/synthetic_plan.json": REPOSITORY_CONFIG,
            "config/verbalization_template.md": REPOSITORY_TEMPLATE,
            "resources/synthetic/plans.jsonl": REPOSITORY_PLANS,
            "config/mimic_tables.json": self.tables,
        }
        for relative, source in sources.items():
            target = repository / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        return repository

    def audit_argv(
        self, corpus: Path, references: Sequence[Path], report: Path
    ) -> list[str]:
        """Argumenty auditu korpusu proti referencím a tomuto configu.

        Returns:
            Argumenty vstupního bodu auditu.
        """
        return [
            "--root",
            str(self.repository_sources(corpus)),
            *(f"--reference={path}" for path in references),
            "--report",
            str(report),
            "--commit",
            COMMIT,
        ]


@pytest.fixture
def outside_repository(tmp_path: Path) -> Path:
    """Dočasný adresář testu, nad kterým neleží žádný git repozitář.

    Skip místo pádu: ``.git`` nad ``tmp_path`` (dotfiles v gitu) je vlastnost
    stroje, ne chyba kódu, a v CI ani v kontejneru nenastane.

    Returns:
        Adresář ``tmp_path``.
    """
    if any((folder / ".git").exists() for folder in tmp_path.resolve().parents):
        pytest.skip(f"nad {tmp_path} leží git repozitář")
    return tmp_path


@pytest.fixture
def audit_files(outside_repository: Path) -> AuditFiles:
    """Soubory pro audit a bránu v dočasném adresáři testu mimo repozitáře.

    Returns:
        Továrna na korpus, reference a config tabulek.
    """
    return AuditFiles(outside_repository)


@pytest.fixture(scope="session")
def gazetteer() -> Gazetteer:
    """Načte veřejný slovník.

    Returns:
        Slovník výrazů z konfigurace repozitáře.
    """
    return load_gazetteer(REPOSITORY_EXTRACTION_TERMS, REPOSITORY_DIAGNOSIS_CANDIDATES)


@pytest.fixture(scope="session")
def rules() -> ReferenceRules:
    """Načte veřejné mapy reference.

    Returns:
        Pravidla včetně kategorií výkonů v obou érách.
    """
    return reference_rules()


@pytest.fixture(scope="session")
def planned_note() -> PlannedNote:
    """Malý plán s jedinou zmínkou CKD a zpráva, která mu odpovídá.

    Returns:
        Plán a text pro kontroly souladu.
    """
    return PlannedNote(_PLAN, _NOTE)


@pytest.fixture(scope="session")
def sampler_config() -> SamplerConfig:
    """Config vzorkovače v repu: hlavičky sekcí a klíčová slova diagnóz.

    Returns:
        Config načtený jednou za běh testů.
    """
    return load_sampler_config(REPOSITORY_CONFIG)


@pytest.fixture(scope="session")
def verbalization_template() -> str:
    """Šablona instrukcí verbalizace v repu.

    Returns:
        Text šablony načtený jednou za běh testů.
    """
    return load_verbalization_template(REPOSITORY_TEMPLATE)


@pytest.fixture(scope="session")
def repository_plans() -> tuple[NotePlan, ...]:
    """Plány zpráv v repu.

    Returns:
        Plány načtené jednou za běh testů.
    """
    return PlansFile(REPOSITORY_PLANS).load()


@pytest.fixture
def synthetic_tables(tmp_path: Path) -> tuple[Path, Path]:
    """Zapíše vstupní tabulky smoketestu a otisky skutečným entrypointem.

    Returns:
        Cesty k discharge a diagnoses_icd s vazbami zdrojů.
    """
    discharge = tmp_path / "mimic" / "parquet" / "discharge.parquet"
    diagnoses = discharge.with_name("diagnoses_icd.parquet")
    assert (
        synthetic_mimic.run(
            paths=synthetic_mimic.SyntheticMimicPaths(
                plans=REPOSITORY_PLANS,
                corpus=REPOSITORY_CORPUS,
                candidates=REPOSITORY_DIAGNOSIS_CANDIDATES,
                manifest=REPOSITORY_MIMIC_MANIFEST,
                discharge=discharge,
                diagnoses=diagnoses,
                procedures=discharge.parent / "procedures_icd.parquet",
                prescriptions=discharge.parent / "prescriptions.parquet",
                patients=discharge.parent / "patients.parquet",
                artifacts=tmp_path,
            )
        )
        is ExitCode.OK
    )
    return discharge, diagnoses


@pytest.fixture
def synthetic_cohort(
    tmp_path: Path, synthetic_tables: tuple[Path, Path]
) -> cohort.CohortPaths:
    """Sestaví kohortu smoketestu nad syntetickými tabulkami.

    Returns:
        Cesty vstupů a ověřené kohorty s manifestem.
    """
    discharge, diagnoses = synthetic_tables
    paths = cohort.CohortPaths(
        discharge=discharge,
        diagnoses=diagnoses,
        candidates=REPOSITORY_DIAGNOSIS_CANDIDATES,
        corpus_rule=REPOSITORY_INPUT_CORPUS,
        cohort=tmp_path / "cohort.parquet",
        manifest=tmp_path / "cohort" / "manifest.json",
    )
    assert cohort.run(paths=paths, environ={}, revision=fixed_revision) is ExitCode.OK
    return paths


@pytest.fixture
def loky_executor() -> Iterator[None]:
    """Ukončí executor, aby jeho procesy nerušily izolaci testů a mutmut."""
    yield
    get_reusable_executor().shutdown(wait=True)
    assert active_children() == []


@pytest.fixture
def torch_runtime(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Izoluje vlákna, determinismus, přesnost konvolucí a cuBLAS mezi testy sítě.

    Yields:
        Jednovláknové prostředí bez přednastaveného cuBLAS.
    """
    torch = pytest.importorskip("torch")
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    precision = torch.backends.cudnn.conv.fp32_precision
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(mode=deterministic, warn_only=warn_only)
        torch.backends.cudnn.conv.fp32_precision = precision
        # Fit může proměnnou vytvořit, i když ji monkeypatch při vstupu nenašel.
        os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)


@pytest.fixture
def translate(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Načte translate.py; testy nahradí části, které potřebují GPU.

    Returns:
        Načtený modul.
    """
    vllm = ModuleType("vllm")
    inputs = ModuleType("vllm.inputs")
    sampling = ModuleType("vllm.sampling_params")
    sampling.RequestOutputKind = SimpleNamespace(FINAL_ONLY="final")  # ty: ignore[unresolved-attribute]
    vllm.LLM = vllm.SamplingParams = object  # ty: ignore[unresolved-attribute]
    inputs.TokensPrompt = dict  # ty: ignore[unresolved-attribute]
    torch = ModuleType("torch")
    # Transformers při prvním načtení zkoumá spec i u náhrady modulu v sys.modules.
    torch.__spec__ = ModuleSpec("torch", loader=None)
    for name, module in (
        ("vllm", vllm),
        ("vllm.inputs", inputs),
        ("vllm.sampling_params", sampling),
        ("torch", torch),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    return load_script(TRANSLATION / "translate.py", monkeypatch)


@pytest.fixture
def records(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Načte sdílený formát záznamů.

    Returns:
        Modul záznamů.
    """
    return load_script(TRANSLATION / "records.py", monkeypatch)


@pytest.fixture
def morphodita_model(tmp_path: Path) -> MorphoditaModel:
    """Připraví archiv se známým obsahem bez sítě.

    Returns:
        Model s URL lokálního ZIPu a správným otiskem.
    """
    archive = tmp_path / "model.zip"
    with ZipFile(archive, "w") as stream:
        stream.writestr("m/x.tagger", b"model")
    return MorphoditaModel(
        archive.as_uri(),
        "m/x.tagger",
        hashlib.sha256(b"model").hexdigest(),
    )
