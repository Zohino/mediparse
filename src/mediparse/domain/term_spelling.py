"""Pravopisné varianty výrazů slovníku entit."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mediparse.domain.extraction_entity import BLANKS, normalized_name
from mediparse.domain.note_text import alternation

if TYPE_CHECKING:
    from collections.abc import Iterable


def canonical_spelling(term: str) -> str:
    """Sjednotí spojovníky, mezery, apostrofy a velikost písmen.

    Returns:
        Kanonický klíč fráze.
    """
    return normalized_name(term.replace("-", " ").replace("'", ""))


def spelling_pattern(terms: Iterable[str]) -> str:
    """Sestaví alternaci pravopisných variant frází.

    Returns:
        Vzor se zaměnitelnými spojovníky a mezerami a volitelným apostrofem.
    """
    # Spojovník nesmí nahradit konec řádku: spojil by dva léky pod sebou.
    return (
        alternation(terms)
        .replace(r"\ ", rf"(?:{BLANKS}|-)")
        .replace(r"\-", r"(?:-|[\t ]+)")
        .replace("'", "'?")
    )
