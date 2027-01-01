"""Složení zmínek do kategorií řádku zprávy a veřejná provenance."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Final, NamedTuple

from pydantic import BaseModel, ConfigDict

from mediparse.domain.assertion import (
    AssertionClassifier,
    AssertionStatus,
    Assessment,
    ensure_family_sections,
)
from mediparse.domain.digest import Sha256
from mediparse.domain.environment import Environment
from mediparse.domain.extraction_entity import Entity, entity_names, selected_entities
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.model_mentions import MentionType
from mediparse.domain.note_sections import section_at, section_spans

if TYPE_CHECKING:
    from collections import Counter
    from collections.abc import Iterator, Sequence

    from mediparse.domain.assertion import AssertionRules
    from mediparse.domain.extraction_scope import EntitySelection, ExtractionCategories
    from mediparse.domain.gazetteer import Gazetteer
    from mediparse.domain.mention_span import MentionSpan
    from mediparse.domain.section_headers import SectionLexicon

RULES_METHOD: Final = "rules"
COUNTED_STATUSES: Final = (AssertionStatus.AFFIRMED, AssertionStatus.UNCERTAIN)


class NoteSlot(NamedTuple):
    """Jedinečná entita v kategorii zprávy se stavem a výběrem."""

    note_id: str
    category: str
    entity: Entity
    status: AssertionStatus
    selected: bool


class MentionEvidence(NamedTuple):
    """Slovníkový doklad včetně vyřazeného stavu bez textu zprávy."""

    note_id: str
    category: str
    entity: Entity
    status: AssertionStatus
    cue: str | None
    expression: str
    mentions: int
    start: int


@dataclass(frozen=True, kw_only=True)
class SlotRules:
    """Společná pravidla skládání řádku pro libovolný hledač zmínek."""

    gazetteer: Gazetteer
    lexicon: SectionLexicon
    categories: ExtractionCategories
    selection: EntitySelection
    assertion: AssertionRules

    def __post_init__(self) -> None:
        """Ověří propojení výběru a rodinných oddílů.

        Raises:
            InvalidInputError: Vybraná entita nebo rodinný oddíl není ve slovníku.
        """
        ensure_family_sections(self.assertion, self.lexicon)
        if unknown := self._selected - self.gazetteer.entities:
            msg = f"Vybrané entity jsou mimo slovník: {entity_names(unknown)}."
            raise InvalidInputError(msg)

    @cached_property
    def _selected(self) -> frozenset[Entity]:
        return selected_entities(self.selection)

    @cached_property
    def _classifier(self) -> AssertionClassifier:
        return AssertionClassifier(self.assertion)

    @cached_property
    def _verified(self) -> frozenset[str]:
        return frozenset(self.categories.verified.values())

    @cached_property
    def candidates(self) -> frozenset[tuple[str, Entity]]:
        """Vrátí kandidáty každé kategorie včetně nevybraných.

        Returns:
            Dvojice kategorie a entity její třídy.
        """
        return frozenset(
            (key, entity)
            for key, category in self.categories.categories.items()
            for entity in self.gazetteer.entities
            if entity.entity_class == category.entity_class
        )

    def slots(
        self,
        note_id: str,
        text: str,
        terms: Sequence[MentionSpan],
        mentions: Sequence[MentionSpan],
    ) -> tuple[NoteSlot, ...]:
        """Určí stavy všech výrazů a sloučí vybrané zmínky s předností tvrzeného stavu.

        Returns:
            Jedinečné entity seřazené podle kategorie, třídy a klíče.
        """
        selected = set(mentions)
        slots: dict[tuple[str, Entity], AssertionStatus] = {}
        for mention, assessment, category, entity in self._assessed(
            note_id, text, terms
        ):
            status = assessment.status
            if mention not in selected or status not in COUNTED_STATUSES:
                continue
            key = (category, entity)
            slots[key] = min(status, slots.get(key, status), key=COUNTED_STATUSES.index)
        return tuple(
            NoteSlot(
                note_id,
                category,
                entity,
                status,
                entity in self._selected or category not in self._verified,
            )
            for (category, entity), status in sorted(slots.items())
        )

    def evidence(
        self, note_id: str, text: str, terms: Sequence[MentionSpan]
    ) -> tuple[MentionEvidence, ...]:
        """Sloučí doklady podle kategorie, entity, stavu, signálu a výrazu.

        Returns:
            Doklady s počtem výskytů a první pozicí.
        """
        rows: dict[
            tuple[str, Entity, AssertionStatus, str | None, str], MentionEvidence
        ] = {}
        for mention, assessment, category, entity in self._assessed(
            note_id, text, terms
        ):
            expression = self.gazetteer.term_of(text[mention.start : mention.end])
            key = (category, entity, assessment.status, assessment.cue, expression)
            previous = rows.get(key)
            rows[key] = (
                previous._replace(
                    mentions=previous.mentions + 1,
                    start=min(previous.start, mention.start),
                )
                if previous
                else MentionEvidence(
                    note_id,
                    category,
                    entity,
                    assessment.status,
                    assessment.cue,
                    expression,
                    1,
                    mention.start,
                )
            )
        return tuple(rows.values())

    def _assessed(
        self, note_id: str, text: str, terms: Sequence[MentionSpan]
    ) -> Iterator[tuple[MentionSpan, Assessment, str, Entity]]:
        sections = section_spans(note_id, text, self.lexicon)
        assessments = self._classifier.assessments(text, terms, sections)
        for mention, assessment in zip(terms, assessments, strict=True):
            section = section_at(sections, mention.start)
            # Stabilní pořadí sdílených výrazů zachová reprodukovatelný otisk dokladů.
            for entity in sorted(
                self.gazetteer.entities_of(text[mention.start : mention.end])
            ):
                yield (
                    mention,
                    assessment,
                    self.categories.category_of(entity.entity_class, section),
                    entity,
                )


class LinkCounts(BaseModel):
    """Počty úseků modelu s výrazem slovníku a bez něj."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    linked: int
    unlinked: int


def link_counts(
    links: Counter[tuple[MentionType, bool]],
) -> dict[MentionType, LinkCounts]:
    """Vrátí počty propojení všech typů včetně nul.

    Returns:
        Součty propojených a nepropojených úseků.
    """
    return {
        kind: LinkCounts(linked=links[kind, True], unlinked=links[kind, False])
        for kind in MentionType
    }


class SlotManifest(BaseModel):
    """Otisky vstupů a tabulky, prostředí a počty zpráv s entitami."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    slots_sha256: Sha256
    cohort_sha256: Sha256
    configs_sha256: dict[str, Sha256]
    environment: Environment
    notes: int
    counts: dict[str, dict[str, dict[AssertionStatus, int]]]

    mentions_sha256: Sha256 | None = None
    links: dict[MentionType, LinkCounts] = {}

    def ensure_method(self, method: str) -> None:
        """Ověří, že právě pravidla nemají zdrojový soubor nálezů modelu.

        Raises:
            InvalidInputError: Typ cesty nesouhlasí s přítomností otisku nálezů.
        """
        if (method == RULES_METHOD) != (self.mentions_sha256 is None):
            msg = f"Cesta {method} neodpovídá typu extrakce: mentions_sha256."
            raise InvalidInputError(msg)
