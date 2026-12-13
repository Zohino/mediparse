"""Deterministické symptomové kódy ICD pro syntetickou EDA."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from mediparse.domain.icd import IcdCode, IcdVersion
from mediparse.synthetic.domain.synthetic_schedule import (
    last_sequences,
    scheduled_codes,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

_SYMPTOMS: Final = (
    (
        2,
        (IcdCode(version=IcdVersion.NINE, code="78650"), "Chest pain, unspecified"),
        (IcdCode(version=IcdVersion.TEN, code="R079"), "Chest pain, unspecified"),
    ),
    (
        4,
        (IcdCode(version=IcdVersion.NINE, code="7840"), "Headache"),
        (IcdCode(version=IcdVersion.TEN, code="R51"), "Headache"),
    ),
    (
        50,
        (IcdCode(version=IcdVersion.NINE, code="7802"), None),
        (IcdCode(version=IcdVersion.TEN, code="R55"), None),
    ),
)


def symptom_tables(
    discharge: Sequence[Mapping[str, str]],
    versions: Mapping[int, IcdVersion],
    diagnoses: Sequence[Mapping[str, str]],
) -> dict[str, list[dict[str, str]]]:
    """Přidá symptomové kódy s pořadím navazujícím na existující diagnózy.

    Returns:
        Nové řádky diagnóz a číselník symptomů pro obě éry.
    """
    rows, entries = scheduled_codes(
        discharge, versions, _SYMPTOMS, last_sequences(diagnoses)
    )
    return {"diagnoses_icd": rows, "d_icd_diagnoses": entries}
