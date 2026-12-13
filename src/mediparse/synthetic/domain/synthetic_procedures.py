"""Deterministické výkony z veřejných kódů HCUP pro syntetickou EDA."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from mediparse.domain.icd import IcdCode, IcdVersion
from mediparse.synthetic.domain.synthetic_schedule import scheduled_codes

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

_PROCEDURES: Final = (
    (
        2,
        (IcdCode(version=IcdVersion.NINE, code="9604"), "INSERT ENDOTRACHEAL TUBE"),
        (
            IcdCode(version=IcdVersion.TEN, code="0BH17EZ"),
            "Insertion of Endotracheal Airway into Trachea, Via Opening",
        ),
    ),
    (
        4,
        (
            IcdCode(version=IcdVersion.NINE, code="9671"),
            "CONT MECH VENT < 96 HRS (Begin 1991)",
        ),
        (
            IcdCode(version=IcdVersion.TEN, code="5A1955Z"),
            "Respiratory Ventilation, Greater than 96 Consecutive Hours",
        ),
    ),
    (
        3,
        (
            IcdCode(version=IcdVersion.NINE, code="3893"),
            "OTHER VENOUS CATH (NEC) (Begin 1989)",
        ),
        (
            IcdCode(version=IcdVersion.TEN, code="02HV33Z"),
            "Insertion of Infusion Dev into Sup Vena Cava, Perc Approach",
        ),
    ),
    (
        5,
        (IcdCode(version=IcdVersion.NINE, code="9904"), "PACKED CELL TRANSFUSION"),
        (
            IcdCode(version=IcdVersion.TEN, code="30233N1"),
            "Transfuse Nonaut Red Blood Cells in Periph Vein, Perc",
        ),
    ),
    (
        7,
        (IcdCode(version=IcdVersion.NINE, code="3995"), "HEMODIALYSIS"),
        (
            IcdCode(version=IcdVersion.TEN, code="5A1D70Z"),
            "Performance of Urinary Filtration, <6 hrs/day",
        ),
    ),
    (
        150,
        (IcdCode(version=IcdVersion.NINE, code="8856"), None),
        (IcdCode(version=IcdVersion.TEN, code="B2111ZZ"), None),
    ),
)


def procedure_tables(
    discharge: Sequence[Mapping[str, str]], versions: Mapping[int, IcdVersion]
) -> dict[str, list[dict[str, str]]]:
    """Přiřadí zprávám kódy podle pořadí a éry pacienta.

    Returns:
        Výkony hospitalizací a číselník použitých kódů.
    """
    rows, entries = scheduled_codes(discharge, versions, _PROCEDURES, {})
    return {"procedures_icd": rows, "d_icd_procedures": entries}
