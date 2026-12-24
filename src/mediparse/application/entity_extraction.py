"""Proudová extrakce entit zpráv a zápis agregované provenance."""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass
from itertools import chain, zip_longest
from typing import TYPE_CHECKING, NamedTuple, Protocol

from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.mention_linking import linked_spans
from mediparse.domain.model_mentions import MentionType
from mediparse.domain.note_slots import COUNTED_STATUSES, LinkCounts, SlotManifest
from mediparse.domain.run_manifest import ensure_lineage

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping, Sequence

    from mediparse.application.ports.corpus import NoteMentionsSource, NoteTexts
    from mediparse.application.ports.provenance import (
        Artifact,
        EnvironmentSource,
        LoadedInput,
        ManifestSink,
    )
    from mediparse.domain.mention_span import MentionSpan
    from mediparse.domain.model_mentions import MentionManifest
    from mediparse.domain.note_slots import NoteSlot, SlotRules

logger = logging.getLogger(__name__)


class MentionFinder(Protocol):
    """Hledání zmínek zaměnitelné mezi stupni extrakce."""

    def mentions(self, text: str) -> Sequence[MentionSpan]:
        """Vrátí úseky zmínek v původním textu."""


class FoundMentions(NamedTuple):
    """Text zprávy s výrazy pro společné určení stavu."""

    note_id: str
    text: str
    terms: Sequence[MentionSpan]
    mentions: Sequence[MentionSpan]
    links: tuple[tuple[MentionType, bool], ...] = ()


class MentionSource(Protocol):
    """Zprávy se zmínkami pro extrakci."""

    def notes(self) -> Iterable[FoundMentions]:
        """Vrátí zprávy v pořadí kohorty."""


@dataclass(frozen=True)
class RuleMentions:
    """Vyhledání výrazů slovníku v celých zprávách."""

    texts: NoteTexts
    search: MentionFinder

    def notes(self) -> Iterator[FoundMentions]:
        """Vrátí všechny výrazy slovníku.

        Yields:
            Text a výrazy jedné zprávy.
        """
        for note_id, text in chain.from_iterable(self.texts.batches()):
            terms = self.search.mentions(text)
            yield FoundMentions(note_id, text, terms, terms)


@dataclass(frozen=True)
class LinkedModelMentions:
    """Převod úseků modelu na výrazy nalezené v celém textu."""

    texts: NoteTexts
    tagged: NoteMentionsSource
    search: MentionFinder

    def notes(self) -> Iterator[FoundMentions]:
        """Ověří souběh zpráv a ponechá překrývající se výrazy.

        Yields:
            Výrazy slovníku a úspěšnost převodu jednotlivých úseků.

        Raises:
            InvalidInputError: Pořadí zpráv nebo rozsah úseku nesouhlasí.
        """
        for note, tagged in zip_longest(
            chain.from_iterable(self.texts.batches()), self.tagged.read()
        ):
            if note is None or tagged is None or note[0] != tagged.note_id:
                msg = "Nálezy modelu neodpovídají pořadí zpráv kohorty."
                raise InvalidInputError(msg)
            note_id, text = note
            terms = self.search.mentions(text)
            spans = set()
            links = []
            for mention in tagged.mentions:
                if not 0 <= mention.span.start < mention.span.end <= len(text):
                    msg = "Úsek modelu leží mimo text zprávy."
                    raise InvalidInputError(msg)
                linked = linked_spans(terms, mention.span)
                spans.update(linked)
                links.append((mention.mention_type, bool(linked)))
            # Asertace potřebuje všechny výrazy slovníku, aby „not“ v názvu
            # „Do not resuscitate“ nepopíralo i vybrané zmínky; úseky modelu nedostává.
            yield FoundMentions(note_id, text, terms, sorted(spans), tuple(links))


class NoteSlotSink(Protocol):
    """Proudový zápis entit po zprávách."""

    def write(self, slots: Iterable[NoteSlot]) -> None:
        """Spotřebuje a zapíše všechny záznamy."""


@dataclass(frozen=True)
class TaggedMentions:
    """Soubor nálezů s manifestem jejich původu."""

    file: Artifact
    manifest: LoadedInput[MentionManifest]


@dataclass(frozen=True, kw_only=True)
class EntityExtractionRun:
    """Složení řádků kohorty se součty včetně nulových kandidátů."""

    rules: SlotRules
    source: MentionSource
    configs: Mapping[str, Artifact]
    cohort: Artifact
    environment: EnvironmentSource
    sink: NoteSlotSink
    slots: Artifact
    manifest: ManifestSink[SlotManifest]
    tagged: TaggedMentions | None = None

    def run(self) -> None:
        """Zjistí provenance před čtením textů a zapíše tabulku i manifest."""
        configs = {key: artifact.sha256() for key, artifact in self.configs.items()}
        cohort = self.cohort.sha256()
        mentions = self.tagged.file.sha256() if self.tagged is not None else None
        if self.tagged is not None:
            ensure_lineage(
                self.tagged.manifest.read().value,
                {"cohort_sha256": cohort, "mentions_sha256": mentions},
                subject="Manifest nálezů neodpovídá extrakci",
            )
        environment = self.environment.capture()
        links: Counter[tuple[MentionType, bool]] = Counter()
        counts = {}
        for category, entity in sorted(self.rules.candidates):
            counts.setdefault(category, {})[entity.key] = dict.fromkeys(
                COUNTED_STATUSES, 0
            )
        notes = 0

        def records() -> Iterator[NoteSlot]:
            nonlocal notes
            for found in self.source.notes():
                notes += 1
                links.update(found.links)
                for slot in self.rules.slots(
                    found.note_id, found.text, found.terms, found.mentions
                ):
                    counts[slot.category][slot.entity.key][slot.status] += 1
                    yield slot

        self.sink.write(records())
        link_counts = (
            {
                kind: LinkCounts(linked=links[kind, True], unlinked=links[kind, False])
                for kind in MentionType
            }
            if mentions is not None
            else {}
        )
        self.manifest.write(
            SlotManifest(
                slots_sha256=self.slots.sha256(),
                cohort_sha256=cohort,
                configs_sha256=configs,
                environment=environment,
                notes=notes,
                counts=counts,
                mentions_sha256=mentions,
                links=link_counts,
            )
        )
        logger.info(
            "Extrakce entit: %d zpráv, %d záznamů entit.",
            notes,
            sum(
                sum(statuses.values())
                for entities in counts.values()
                for statuses in entities.values()
            ),
        )
        if mentions is not None:
            logger.info("Převod úseků modelu: %s.", link_counts)
