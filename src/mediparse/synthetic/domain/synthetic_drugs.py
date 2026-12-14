"""Deterministické předpisy, výdeje a podání z veřejných generických názvů."""

from __future__ import annotations

from collections import Counter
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
_EMAR: Final = (
    (2, "Administered", "both"),
    (3, "Not Given", "both"),
    (7, "Applied", "poe"),
    (30, None, "both"),
)
_PHARMACY: Final = (
    (2, "Acetaminophen", None),
    (3, "Heparin", IcdVersion.NINE),
    (7, "Furosemide", None),
)


def _era_notes(
    discharge: Sequence[Mapping[str, str]],
    versions: Mapping[int, IcdVersion],
    step: int,
    era: IcdVersion | None,
) -> list[Mapping[str, str]]:
    """Vybere zprávy rozvrhu omezené volitelnou érou.

    Returns:
        Zprávy vybrané éry, nebo všech ér bez omezení.
    """
    return [
        note
        for note, version in scheduled_notes(discharge, versions, step)
        if era in {None, version}
    ]


def drug_tables(
    discharge: Sequence[Mapping[str, str]], versions: Mapping[int, IcdVersion]
) -> dict[str, list[dict[str, str]]]:
    """Přiřadí předpisy, výdeje a podání podle rozvrhu a éry pacienta.

    Returns:
        Tabulky prescriptions, pharmacy a emar se syntetickými názvy.
    """
    prescriptions = []
    sequences: Counter[str] = Counter()
    for step, name, drug_type, era in _PRESCRIPTIONS:
        for note in _era_notes(discharge, versions, step, era):
            subject = note["subject_id"]
            sequences[subject] += 1
            row = {
                "subject_id": note["subject_id"],
                "hadm_id": note["hadm_id"],
                "drug_type": drug_type,
                "pharmacy_id": str(len(prescriptions) + 1),
                "poe_id": f"{subject}-{sequences[subject]}",
            }
            # Chybějící buňku doplní kanárek; render musí skrýt název pod deseti zprávami.
            if name is not None:
                row["drug"] = name
            prescriptions.append(row)
    pharmacy = []
    for step, name, era in _PHARMACY:
        pharmacy.extend(
            {
                "subject_id": note["subject_id"],
                "hadm_id": note["hadm_id"],
                "medication": name,
            }
            for note in _era_notes(discharge, versions, step, era)
        )
    ten_orders = [
        order
        for order in prescriptions
        if versions[int(order["subject_id"])] is IcdVersion.TEN
    ]
    emar = []
    for step, event, link in _EMAR:
        for order in ten_orders[::step]:
            row = {key: order[key] for key in ("subject_id", "hadm_id", "poe_id")}
            if link == "both":
                row["pharmacy_id"] = order["pharmacy_id"]
            # Chybějící událost doplní kanárek; render musí skrýt hodnotu pod deseti zprávami.
            if event is not None:
                row["event_txt"] = event
            emar.append(row)
    return {"prescriptions": prescriptions, "pharmacy": pharmacy, "emar": emar}
