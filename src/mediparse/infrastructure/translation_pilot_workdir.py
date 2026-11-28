"""Pracovní soubory pilotu překladu obsahující texty a identifikátory zpráv."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path


def write_note_texts(directory: Path, notes: Iterable[tuple[str, str]]) -> int:
    """Zapíše zprávy v UTF-8 do samostatných textových souborů.

    Returns:
        Počet zapsaných zpráv.
    """
    directory.mkdir(parents=True, exist_ok=True)
    count = 0
    for note_id, text in notes:
        (directory / f"{note_id}.txt").write_text(text, encoding="utf-8")
        count += 1
    return count
