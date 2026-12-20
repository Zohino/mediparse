"""Hledání nejdelších zmínek ve dvou skupinách tříd."""

from __future__ import annotations

import heapq
import re
from dataclasses import dataclass
from functools import cached_property
from itertools import groupby
from operator import itemgetter
from typing import TYPE_CHECKING

from mediparse.domain.extraction_scope import EntityClass
from mediparse.domain.mention_span import MentionSpan
from mediparse.domain.note_text import alternation
from mediparse.domain.term_spelling import spelling_pattern

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mediparse.domain.extraction_entity import Entity
    from mediparse.domain.gazetteer import Gazetteer


@dataclass(frozen=True)
class GazetteerSearch:
    """Slovníkové hledání bez filtrování statusu či oddílu zprávy."""

    gazetteer: Gazetteer

    @cached_property
    def _patterns(self) -> tuple[re.Pattern[str], ...]:
        patterns = []
        # Faktor „long-term aspirin“ nesmí vytlačit lék aspirin; ostatní třídy
        # soutěží spolu, aby „Robitussin DM“ nedalo přes DM také diabetes.
        for health_factors in (False, True):
            phrases, acronyms = (
                _group_terms(terms, health_factors=health_factors)
                for terms in (self.gazetteer.phrases, self.gazetteer.acronyms)
            )
            if phrases or acronyms:
                patterns.append(_search_pattern(phrases, acronyms))
        return tuple(patterns)

    def mentions(self, text: str) -> tuple[MentionSpan, ...]:
        """Najde nejdelší nepřekrývající se zmínky uvnitř každé skupiny.

        Returns:
            Jedinečné úseky seřazené podle začátku a konce.
        """
        spans: set[MentionSpan] = set()
        for pattern in self._patterns:
            spans.update(_nonoverlapping(text, pattern))
        return tuple(sorted(spans))


def _group_terms(
    terms: Mapping[str, frozenset[Entity]], *, health_factors: bool
) -> list[str]:
    selected = []
    for term, entities in terms.items():
        if any(
            (entity.entity_class is EntityClass.HEALTH_FACTORS) == health_factors
            for entity in entities
        ):
            selected.append(term)
    return selected


def _search_pattern(phrases: list[str], acronyms: list[str]) -> re.Pattern[str]:
    # Seskupení podle prvního znaku zrychluje plochou alternaci asi desetkrát.
    phrase_groups = [
        re.escape(first) + "(?:" + spelling_pattern(term[1:] for term in group) + ")"
        for first, group in groupby(sorted(phrases), key=itemgetter(0))
    ]
    alternatives = []
    # Regex bere první vyhovující alternativu: fráze musí předcházet zkratkám,
    # jinak by „HIV infection“ skončila u HIV.
    if phrase_groups:
        alternatives.append("(?i:" + "|".join(phrase_groups) + ")")
    if acronyms:
        alternatives.append(alternation(acronyms))
    # Lookahead najde i začátky uvnitř jiného výskytu pro výběr nejdelšího výrazu.
    # Bez ASCII by dlouhé s (U+017F) zastoupilo s a entities_of by úsek nepoznalo.
    return re.compile(
        r"(?<![A-Za-z0-9])(?=((?:" + "|".join(alternatives) + r")(?![A-Za-z0-9])))",
        re.ASCII,
    )


def _nonoverlapping(text: str, pattern: re.Pattern[str]) -> list[MentionSpan]:
    pending = [
        (match.start(1) - match.end(1), match.start(1), match.end(1))
        for match in pattern.finditer(text)
    ]
    heapq.heapify(pending)
    kept: list[MentionSpan] = []
    while pending:
        _, start, end = heapq.heappop(pending)
        clash = min(
            (span for span in kept if start < span.end and span.start < end),
            default=None,
        )
        if clash is None:
            kept.append(MentionSpan(start, end))
            continue
        # Po vytlačení „heparin sodium“ musí zůstat kratší „heparin“.
        match = pattern.match(text, start, clash.start)
        if match is not None:
            heapq.heappush(pending, (start - match.end(1), start, match.end(1)))
    return kept
