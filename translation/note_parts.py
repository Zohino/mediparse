# /// script
# requires-python = ">=3.13"
# ///
"""Dělí zprávu na části, které se vejdou do okna překladu, a skládá je zpátky.

Dělí po sekcích, záložně po blocích, řádcích, slovech a znacích.
Modul nezná tokenizér, vejde-li se text, určuje predikát od volajícího.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

BLOCK_SEPARATOR: Final = "\n\n"
LINE_SEPARATOR: Final = "\n"

# Slova nesou bílé znaky, aby části zůstaly podřetězci zprávy pro part_starts.
WORD: Final = re.compile(r"\S+\s*")


def split(sections: tuple[str, ...], fits: Callable[[str], bool]) -> list[str]:
    """Rozdělí text na části, z nichž každá splní ``fits``.

    Když se nevejde ani jeden znak, vyvolá ``ValueError``.

    Args:
        sections: Původní texty sekcí celé zprávy.
        fits: Predikát, zda se text vejde do okna i s rezervou na překlad.

    Returns:
        ``[text]`` beze změny, když se vejde celý, jinak hladově zbalené části.
    """
    text = "".join(sections)
    if fits(text):
        return [text]
    parts: list[str] = []
    current = ""
    for section in sections:
        if fits((current + section).strip()):
            current += section
            continue
        if current.strip():
            parts.append(current.strip())
        current = ""
        if fits(section.strip()):
            current = section
        else:
            parts.extend(_split_blocks(section, fits))
    if current.strip():
        parts.append(current.strip())
    return parts


def _split_blocks(text: str, fits: Callable[[str], bool]) -> list[str]:
    parts: list[str] = []
    current: list[str] = []
    for block in _units(text, BLOCK_SEPARATOR):
        if fits(BLOCK_SEPARATOR.join([*current, block])):
            current.append(block)
            continue
        if current:
            parts.append(BLOCK_SEPARATOR.join(current))
        current = []
        if fits(block):
            current.append(block)
        else:
            parts.extend(
                _pack(_units(block, LINE_SEPARATOR), LINE_SEPARATOR, fits, _split_words)
            )
    if current:
        parts.append(BLOCK_SEPARATOR.join(current))
    return parts


def join(parts: Sequence[str]) -> str:
    """Spojí přeložené části do jedné zprávy.

    Args:
        parts: Části v pořadí zprávy.

    Returns:
        Části bez okrajových mezer oddělené prázdným řádkem.
    """
    return BLOCK_SEPARATOR.join(part.strip() for part in parts)


def part_ids(note_id: str, count: int) -> list[str]:
    """Určí ID požadavků pro části zprávy.

    Args:
        note_id: ID zprávy.
        count: Počet částí.

    Returns:
        ``[note_id]`` pro jednu část, jinak ``note_id/1`` až ``note_id/count``.
    """
    if count == 1:
        return [note_id]
    return [f"{note_id}/{number}" for number in range(1, count + 1)]


def _units(text: str, separator: str) -> list[str]:
    return [unit for unit in map(str.strip, text.split(separator)) if unit]


def _pack(
    units: Sequence[str],
    separator: str,
    fits: Callable[[str], bool],
    finer: Callable[[str, Callable[[str], bool]], list[str]],
) -> list[str]:
    parts: list[str] = []
    current: list[str] = []
    for unit in units:
        if not fits(unit.strip()):
            if current:
                parts.append(separator.join(current).strip())
            current = []
            parts.extend(finer(unit.strip(), fits))
            continue
        if current and not fits(separator.join([*current, unit]).strip()):
            parts.append(separator.join(current).strip())
            current = []
        current.append(unit)
    if current:
        parts.append(separator.join(current).strip())
    return parts


def _split_words(line: str, fits: Callable[[str], bool]) -> list[str]:
    return _pack(WORD.findall(line), "", fits, _split_characters)


def _split_characters(word: str, fits: Callable[[str], bool]) -> list[str]:
    return _pack(list(word), "", fits, _refuse)


def _refuse(_character: str, _fits: Callable[[str], bool]) -> list[str]:
    msg = "Znak se nevejde do okna."
    raise ValueError(msg)
