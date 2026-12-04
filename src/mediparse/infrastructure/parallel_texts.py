"""Párování a čtení anglických txt a českého parquetu veřejné syntetiky."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.language import Language
from mediparse.infrastructure.note_table import ParquetNoteTable

if TYPE_CHECKING:
    from pathlib import Path


def read_parallel(english: Path, czech: Path) -> list[tuple[str, str, str]]:
    """Spáruje veřejné texty podle note_id a zachová jejich konce řádků.

    Returns:
        Identifikátor páru a oba texty v pořadí note_id.

    Raises:
        InvalidInputError: Chybí zprávy, protějšek, česká tabulka nebo platný UTF-8
            obsah; tabulka má jiné schéma, jazyk nebo duplicitní note_id.
    """
    en = {path.stem: _read_text(path) for path in english.glob("*.txt")}
    cs = ParquetNoteTable(czech).texts(Language.CS)
    if not en and not cs:
        msg = f"Ve zdrojích {english} a {czech} nejsou žádné zprávy."
        raise InvalidInputError(msg)
    missing = sorted(en.keys() ^ cs.keys())
    if missing:
        msg = f"Zpráva nemá protějšek: {', '.join(missing)}."
        raise InvalidInputError(msg)
    return [(note_id, en[note_id], cs[note_id]) for note_id in sorted(en)]


def _read_text(path: Path) -> str:
    try:
        return path.read_bytes().decode("utf-8")
    except (OSError, UnicodeError) as error:
        msg = f"Syntetický pár {path.name} nelze přečíst: {type(error).__name__}."
        raise InvalidInputError(msg) from None


@dataclass(frozen=True)
class ParallelTextFiles:
    """Adresář anglických txt a český parquet ve schématu kohorty."""

    english: Path
    czech: Path

    def read(self) -> list[tuple[str, str, str]]:
        """Načte spárované texty.

        Returns:
            Identifikátor a oba texty každého páru.
        """
        return read_parallel(self.english, self.czech)
