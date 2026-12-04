"""Složení překladu a vazba českého korpusu na plán."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Final

from mediparse.domain.note_text import DEID

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mediparse.domain.translation_plan import Masking

_NUMBERED: Final = re.compile(r"\[\[\s*(\d+)\s*\]\]")


def restored_markers(text: str) -> str:
    """Změní každou značku [[n]], i s mezerami uvnitř a s libovolným číslem, na ___.

    Returns:
        Text se značkami ___.
    """
    return _NUMBERED.sub(DEID, text)


def joined_translation(parts: Sequence[str], masking: Masking | None = None) -> str:
    """Složí přeložené části do zprávy tak, jak ji zapisuje sběr překladů.

    Args:
        parts: Přeložené části zprávy v pořadí požadavků.
        masking: Maskování značek v překladu; když je nastaveno, vrátí se značky ___.

    Returns:
        Části bez okrajových mezer oddělené prázdným řádkem; řádky bez koncových
        mezer, text končí novým řádkem.
    """
    text = "\n\n".join(part.strip() for part in parts)
    if masking is not None:
        text = restored_markers(text)
    return "".join(f"{line.rstrip()}\n" for line in text.strip().splitlines())
