"""Převod úseku modelu na překrývající se výrazy slovníku."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mediparse.domain.mention_span import MentionSpan


def linked_spans(
    terms: Sequence[MentionSpan], mention: MentionSpan
) -> tuple[MentionSpan, ...]:
    """Vybere výrazy s neprázdným průnikem polootevřených úseků.

    Returns:
        Výrazy v pořadí vstupu.
    """
    return tuple(
        term for term in terms if term.start < mention.end and mention.start < term.end
    )
