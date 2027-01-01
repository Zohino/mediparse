"""Sdílené porty hledání zmínek v textech."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from mediparse.domain.found_mentions import FoundMentions
    from mediparse.domain.mention_span import MentionSpan
    from mediparse.domain.model_mentions import ModelMention


class MentionFinder(Protocol):
    """Hledání zmínek zaměnitelné mezi stupni extrakce."""

    def mentions(self, text: str) -> Sequence[MentionSpan]:
        """Vrátí úseky zmínek v původním textu."""


class MentionTagger(Protocol):
    """Označování dávek zpráv v pořadí vstupu."""

    def tag(self, texts: Sequence[str]) -> list[tuple[ModelMention, ...]]:
        """Vrátí seřazené nálezy každého vstupního textu."""


class MentionSource(Protocol):
    """Zprávy se zmínkami pro extrakci."""

    def notes(self) -> Iterable[FoundMentions]:
        """Vrátí zprávy v pořadí kohorty."""
