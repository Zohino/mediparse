"""Deterministická ambulantní měření z veřejných názvů MIMIC."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence


def omr_rows(subject_ids: Sequence[int]) -> list[dict[str, str]]:
    """Přiřadí měření podle pozice v předaném pořadí pacientů.

    Returns:
        Řádky omr včetně svědků kanárku bez názvu měření.
    """
    rows = []
    for index, subject in enumerate(subject_ids):
        measurements = [("BMI (kg/m2)", "27.5", "2154-06-01")]
        if index % 2 == 0:
            measurements.append(("Blood Pressure", "120/80", "2155-01-01"))
        if index % 3 == 0:
            measurements.append(("Weight (Lbs)", "170.4", "2154-12-20"))
        if index % 5 == 0:
            measurements.append(("eGFR", ">60", "2155-01-01"))
        if index == 0:
            measurements.append(("Height (Inches)", "65", "2155-01-01"))
        rows.extend(
            {
                "subject_id": str(subject),
                "result_name": name,
                "result_value": value,
                "chartdate": date,
            }
            for name, value, date in measurements
        )
        # Kanárek doplní unikátní název; ten nesmí projít do výstupů sešitu.
        if index % 50 == 0:
            rows.append({
                "subject_id": str(subject),
                "result_value": "1",
                "chartdate": "2155-01-01",
            })
    return rows
