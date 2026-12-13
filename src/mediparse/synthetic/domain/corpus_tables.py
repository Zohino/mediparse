"""Tabulky EDA s fakty syntetického korpusu, pokrytím, demografií, výsledky přijetí, měřeními, výkony, léky a symptomy."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from mediparse.domain.icd import IcdCode, IcdVersion
from mediparse.domain.inputs import InvalidInputError
from mediparse.synthetic.domain.note_structure import Sex
from mediparse.synthetic.domain.synthetic_coverage import coverage_diagnoses
from mediparse.synthetic.domain.synthetic_drugs import drug_tables
from mediparse.synthetic.domain.synthetic_mimic import TIMESTAMP
from mediparse.synthetic.domain.synthetic_omr import omr_rows
from mediparse.synthetic.domain.synthetic_outcomes import admission_outcome, death
from mediparse.synthetic.domain.synthetic_procedures import procedure_tables
from mediparse.synthetic.domain.synthetic_schedule import scheduled_notes
from mediparse.synthetic.domain.synthetic_symptoms import symptom_tables

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from mediparse.domain.icd import DiagnosisCodes
    from mediparse.synthetic.domain.note_plan import NotePlan

_ERAS: Final = {IcdVersion.NINE: "2008 - 2010", IcdVersion.TEN: "2017 - 2019"}
_ANCHOR_AGES: Final = (15, 25, 35, 45, 55, 65, 75, 91)


def corpus_tables(
    plans: Sequence[NotePlan],
    discharge: Sequence[Mapping[str, str]],
    diagnoses: Sequence[Mapping[str, str]],
    codes: DiagnosisCodes,
) -> dict[str, list[dict[str, str]]]:
    """Doplní discharge a diagnoses_icd o pokrytí EDA a syntetické charakteristiky.

    Přidá demografii, výsledky přijetí, úmrtí, měření omr, výkony, léky, symptomy a číselníky.

    Returns:
        Tabulky EDA s korpusovými fakty a doplněným pokrytím.

    Raises:
        InvalidInputError: Plány neodpovídají zprávám, pohlaví pacienta se liší,
            pacient nemá zprávu nebo právě jednu verzi ICD, chybí skupina pokrytí
            nebo kód nepatří do očekávané skupiny.
    """
    _validate_plans_for_notes(plans, {row["note_id"] for row in discharge})
    versions = _patient_versions(discharge, diagnoses)
    # Kódy bez labelu jsou svědci EDA; smoketest dál používá jen fakta plánu.
    coverage = coverage_diagnoses(
        plans, diagnoses, {row["note_id"]: row["hadm_id"] for row in discharge}, codes
    )
    tables = {
        "discharge": [dict(row) for row in discharge],
        "diagnoses_icd": [*map(dict, diagnoses), *coverage],
    }
    by_subject = {plan.subject_id: plan for plan in plans}
    subjects = sorted(versions)
    indices = {subject: index for index, subject in enumerate(subjects)}
    tables["patients"] = [
        {
            "subject_id": str(subject),
            "gender": {Sex.FEMALE: "F", Sex.MALE: "M"}[by_subject[subject].sex],
            "anchor_age": str(_ANCHOR_AGES[indices[subject] % len(_ANCHOR_AGES)]),
            "anchor_year": "2150",
            "anchor_year_group": _ERAS[versions[subject]],
            **death(indices[subject]),
        }
        for subject in subjects
    ]
    tables["admissions"] = [
        _admission(row, indices[int(row["subject_id"])], index)
        for index, (row, _) in enumerate(scheduled_notes(discharge, versions, 1))
    ]
    tables["d_icd_diagnoses"] = _dictionary(tables["diagnoses_icd"], codes)
    symptoms = symptom_tables(discharge, versions, tables["diagnoses_icd"])
    for name, rows in symptoms.items():
        tables[name].extend(rows)
    tables.update(procedure_tables(tables["discharge"], versions))
    tables.update(drug_tables(tables["discharge"], versions))
    tables["omr"] = omr_rows(subjects)
    return tables


def _patient_versions(
    discharge: Sequence[Mapping[str, str]], diagnoses: Sequence[Mapping[str, str]]
) -> dict[int, IcdVersion]:
    versions: dict[int, set[IcdVersion]] = {
        int(row["subject_id"]): set() for row in discharge
    }
    for row in diagnoses:
        subject = int(row["subject_id"])
        if subject not in versions:
            msg = f"Pacient {subject} má kód ICD bez propouštěcí zprávy."
            raise InvalidInputError(msg)
        versions[subject].add(IcdVersion(int(row["icd_version"])))
    result = {}
    for subject, values in versions.items():
        if len(values) > 1:
            msg = f"Pacient {subject} má kódy více verzí ICD."
            raise InvalidInputError(msg)
        if not values:
            msg = f"Pacient {subject} nemá žádný kód ICD."
            raise InvalidInputError(msg)
        result[subject] = next(iter(values))
    return result


def _validate_plans_for_notes(
    plans: Sequence[NotePlan],
    note_ids: set[str],
) -> None:
    by_note = {plan.note_id: plan for plan in plans}
    if without_plan := note_ids - by_note.keys():
        msg = f"Zprávy bez plánu: {', '.join(sorted(without_plan))}."
        raise InvalidInputError(msg)
    if without_note := by_note.keys() - note_ids:
        msg = f"Plány bez zprávy: {', '.join(sorted(without_note))}."
        raise InvalidInputError(msg)
    sexes: dict[int, Sex] = {}
    for plan in plans:
        sex = sexes.setdefault(plan.subject_id, plan.sex)
        if sex is not plan.sex:
            msg = f"Pacient {plan.subject_id} má v plánech různé pohlaví."
            raise InvalidInputError(msg)


def _admission(
    row: Mapping[str, str], patient_index: int, note_index: int
) -> dict[str, str]:
    index = patient_index % 2
    return {
        "subject_id": row["subject_id"],
        "hadm_id": row["hadm_id"],
        "admittime": TIMESTAMP,
        **admission_outcome(note_index),
        "insurance": ("Medicare", "Private")[index],
        "marital_status": ("MARRIED", "SINGLE")[index],
        "race": ("WHITE", "BLACK/AFRICAN AMERICAN")[index],
        "language": ("English", "Spanish")[index],
    }


def _dictionary(
    rows: Sequence[Mapping[str, str]], codes: DiagnosisCodes
) -> list[dict[str, str]]:
    pairs = sorted({(row["icd_code"], row["icd_version"]) for row in rows})
    result = []
    for code, version in pairs:
        diagnosis = codes.diagnosis_of(
            IcdCode(version=IcdVersion(int(version)), code=code)
        )
        title = diagnosis.value if diagnosis is not None else "filler"
        result.append({
            "icd_code": code,
            "icd_version": version,
            "long_title": f"{title} ICD-{version}",
        })
    return result
