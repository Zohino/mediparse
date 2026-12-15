"""Čtení řádků General Equivalence Mappings."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Final, NamedTuple

from mediparse.domain.icd import IcdCode, IcdVersion
from mediparse.domain.inputs import InvalidInputError
from mediparse.infrastructure.input_file import parse_file

if TYPE_CHECKING:
    from pathlib import Path

NO_DIAGNOSIS: Final = "NoDx"
_COMBINATION_FLAG: Final = 2
_FIELDS: Final = 3
_FLAG_LENGTH: Final = 5


class GemRow(NamedTuple):
    """Jeden řádek GEMs: zdroj, cíl (None pro NoDx) a příznak kombinačního záznamu."""

    source: IcdCode
    target: IcdCode | None
    combination: bool


def read_gem_rows(
    path: Path, source_version: IcdVersion, target_version: IcdVersion
) -> list[GemRow]:
    """Přečte soubor GEMs ve tvaru `zdroj cíl příznaky` oddělený mezerami.

    Returns:
        Řádky souboru v pořadí, v jakém jsou v něm.

    Raises:
        InvalidInputError: Soubor nelze přečíst nebo řádek nemá tři pole.
    """
    return parse_file(
        path,
        partial(_parse, source_version=source_version, target_version=target_version),
    )


def _parse(
    text: str, *, source_version: IcdVersion, target_version: IcdVersion
) -> list[GemRow]:
    rows = []
    for line in text.splitlines():
        fields = line.split()
        if len(fields) != _FIELDS:
            msg = f"Řádek GEMs nemá {_FIELDS} pole."
            raise InvalidInputError(msg)
        source, target, flags = fields
        if len(flags) != _FLAG_LENGTH or not flags.isdecimal():
            msg = "Řádek GEMs má neplatné příznaky."
            raise InvalidInputError(msg)
        rows.append(
            GemRow(
                source=IcdCode(version=source_version, code=source),
                target=None
                if target == NO_DIAGNOSIS
                else IcdCode(version=target_version, code=target),
                combination=flags[_COMBINATION_FLAG] != "0",
            )
        )
    if not rows:
        msg = "Soubor GEMs je prázdný."
        raise InvalidInputError(msg)
    return rows
