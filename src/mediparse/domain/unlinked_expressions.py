"""Četnosti úseků mimo slovník a pravidla jejich zveřejnění."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final, NamedTuple

from pydantic import BaseModel, ConfigDict

from mediparse.domain.digest import Sha256
from mediparse.domain.environment import Environment
from mediparse.domain.model_mentions import MentionType
from mediparse.domain.note_slots import LinkCounts

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

# Vzácný výraz je doslovný úryvek zprávy; zveřejnění vyžaduje obě meze.
MINIMUM_EXPRESSION_NOTES: Final = 10
EXPRESSION_SHARE_DENOMINATOR: Final = 100


def publishable_notes(total: int) -> int:
    """Určí počet zpráv nutný pro zveřejnění výrazu.

    Returns:
        Vyšší z absolutní a podílové meze.
    """
    return max(MINIMUM_EXPRESSION_NOTES, -(-total // EXPRESSION_SHARE_DENOMINATOR))


class ExpressionFrequency(NamedTuple):
    """Četnost jednoho pravopisně sjednoceného výrazu daného typu."""

    mention_type: MentionType
    expression: str
    notes: int
    mentions: int


@dataclass
class ExpressionCounts:
    """Součty zpráv a označení se sdílenými řetězcovými klíči."""

    # Dvojice (typ, výraz) v klíči by zabrala o dvě třetiny víc paměti
    # a horní mez by přesáhla strop běhu.
    _notes: dict[MentionType, Counter[str]] = field(
        default_factory=lambda: {kind: Counter() for kind in MentionType}
    )
    _mentions: dict[MentionType, Counter[str]] = field(
        default_factory=lambda: {kind: Counter() for kind in MentionType}
    )

    def add(self, expressions: Iterable[tuple[MentionType, str]]) -> None:
        """Přičte označení jedné zprávy a každý výraz nejvýš jednou k DF."""
        found = list(expressions)
        for kind, expression in found:
            self._mentions[kind][expression] += 1
        for kind, expression in set(found):
            self._notes[kind][expression] += 1

    def frequencies(self) -> Iterator[ExpressionFrequency]:
        """Vydá všechny výrazy podle typu, sestupné DF a pravopisu.

        Yields:
            Četnost jednoho výrazu bez sestavení celého seznamu řádků.
        """
        for kind in MentionType:
            counts = self._notes[kind]
            for expression in sorted(counts, key=lambda text: (-counts[text], text)):
                yield ExpressionFrequency(
                    kind,
                    expression,
                    counts[expression],
                    self._mentions[kind][expression],
                )


def is_publishable(row: ExpressionFrequency, minimum_notes: int) -> bool:
    """Posoudí práh a neprázdnost sjednoceného textu.

    Returns:
        Zda smí být výraz zveřejněn.
    """
    return row.notes >= minimum_notes and bool(row.expression)


class UnlinkedExpressionsManifest(BaseModel):
    """Původ tabulek výrazů, práh a ověřené počty propojení."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    all_expressions_sha256: Sha256
    expressions_sha256: Sha256
    mentions_sha256: Sha256
    cohort_sha256: Sha256
    slots_manifest_sha256: Sha256
    configs_sha256: dict[str, Sha256]
    environment: Environment
    notes: int
    minimum_notes: int
    links: dict[MentionType, LinkCounts]
