"""Čte záznamy pracovního adresáře překladu."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path

type Record = dict[str, Any]


def read_records(path: Path) -> list[Record]:
    """Načte záznamy JSON Lines a přeskočí prázdné řádky.

    Returns:
        Záznamy v pořadí řádků, nebo prázdný seznam, když soubor neexistuje.
    """
    if not path.exists():
        return []
    # splitlines() láme i na U+0085 a U+2028, které _append s ensure_ascii=False
    # nechá v řetězci nezakódované; JSON Lines se dělí jen na LF.
    lines = path.read_text(encoding="utf-8").split("\n")
    return [json.loads(line) for line in lines if line.strip()]
