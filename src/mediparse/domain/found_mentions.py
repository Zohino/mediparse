"""Slovníkové zmínky a propojení modelu jedné zprávy."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mediparse.domain.mention_span import MentionSpan
    from mediparse.domain.model_mentions import MentionType, ModelMention


class ModelLink(NamedTuple):
    """Úsek modelu s výsledkem propojení se slovníkem."""

    mention: ModelMention
    linked: bool

    @property
    def key(self) -> tuple[MentionType, bool]:
        """Vrátí klíč pro sčítání propojení.

        Returns:
            Typ úseku a výsledek propojení.
        """
        return self.mention.mention_type, self.linked


class FoundMentions(NamedTuple):
    """Text zprávy s výrazy pro společné určení stavu."""

    note_id: str
    text: str
    terms: Sequence[MentionSpan]
    mentions: Sequence[MentionSpan]
    links: tuple[ModelLink, ...] = ()
