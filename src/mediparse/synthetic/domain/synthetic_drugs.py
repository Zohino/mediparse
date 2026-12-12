"""Deterministické předpisy a výdeje z veřejných generických názvů."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from mediparse.domain.icd import IcdVersion
from mediparse.synthetic.domain.synthetic_schedule import scheduled_notes

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

_PRESCRIPTIONS: Final = (
    (2, "Acetaminophen", "MAIN", None),
    (6, "ACETAMINOPHEN ", "MAIN", None),
    (3, "Heparin", "MAIN", IcdVersion.NINE),
    (4, "Sodium Chloride 0.9%", "BASE", None),
    (5, "Potassium Chloride", "ADDITIVE", None),
    (50, None, "MAIN", None),
)
_PHARMACY: Final = (
    (2, "Acetaminophen", None),
    (3, "Heparin", IcdVersion.NINE),
    (7, "Furosemide", None),
)


def drug_tables(
    discharge: Sequence[Mapping[str, str]], versions: Mapping[int, IcdVersion]
) -> dict[str, list[dict[str, str]]]:
    """Přiřadí předpisy a výdeje zprávám podle rozvrhu a éry pacienta.

    Returns:
        Tabulky prescriptions a pharmacy se syntetickými názvy.
    """
    prescriptions = []
    for step, name, drug_type, era in _PRESCRIPTIONS:
        for note, version in scheduled_notes(discharge, versions, step):
            if era is not None and version is not era:
                continue
            row = {
                "subject_id": note["subject_id"],
                "hadm_id": note["hadm_id"],
                "drug_type": drug_type,
            }
            # Chybějící buňku doplní kanárek; render musí skrýt název pod deseti zprávami.
            if name is not None:
                row["drug"] = name
            prescriptions.append(row)
    pharmacy = []
    for step, name, era in _PHARMACY:
        for note, version in scheduled_notes(discharge, versions, step):
            if era is None or version is era:
                pharmacy.append({
                    "subject_id": note["subject_id"],
                    "hadm_id": note["hadm_id"],
                    "medication": name,
                })
    return {"prescriptions": prescriptions, "pharmacy": pharmacy}
