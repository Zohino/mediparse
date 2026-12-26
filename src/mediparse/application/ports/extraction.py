"""Sdílené porty hledání zmínek v textech."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mediparse.domain.mention_span import MentionSpan


class MentionFinder(Protocol):
    """Hledání zmínek zaměnitelné mezi stupni extrakce."""

    def mentions(self, text: str) -> Sequence[MentionSpan]:
        """Vrátí úseky zmínek v původním textu."""
