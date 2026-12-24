"""Proudová extrakce entit zpráv a zápis agregované provenance."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from mediparse.domain.note_slots import COUNTED_STATUSES, SlotManifest

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping, Sequence

    from mediparse.application.ports.corpus import NoteTexts
    from mediparse.application.ports.provenance import (
        Artifact,
        EnvironmentSource,
        ManifestSink,
    )
    from mediparse.domain.mention_span import MentionSpan
    from mediparse.domain.note_slots import NoteSlot, SlotRules

logger = logging.getLogger(__name__)


class MentionFinder(Protocol):
    """Hledání zmínek zaměnitelné mezi stupni extrakce."""

    def mentions(self, text: str) -> Sequence[MentionSpan]:
        """Vrátí úseky zmínek v původním textu."""


class NoteSlotSink(Protocol):
    """Proudový zápis entit po zprávách."""

    def write(self, slots: Iterable[NoteSlot]) -> None:
        """Spotřebuje a zapíše všechny záznamy."""


@dataclass(frozen=True, kw_only=True)
class EntityExtractionRun:
    """Složení řádků kohorty se součty včetně nulových kandidátů."""

    rules: SlotRules
    finder: MentionFinder
    texts: NoteTexts
    configs: Mapping[str, Artifact]
    cohort: Artifact
    environment: EnvironmentSource
    sink: NoteSlotSink
    slots: Artifact
    manifest: ManifestSink[SlotManifest]

    def run(self) -> None:
        """Zjistí provenance před čtením textů a zapíše tabulku i manifest."""
        configs = {
            key: artifact.sha256() for key, artifact in sorted(self.configs.items())
        }
        cohort = self.cohort.sha256()
        environment = self.environment.capture()
        counts = {}
        for category, entity in sorted(self.rules.candidates):
            counts.setdefault(category, {})[entity.key] = dict.fromkeys(
                COUNTED_STATUSES, 0
            )
        notes = 0

        def records() -> Iterator[NoteSlot]:
            nonlocal notes
            for batch in self.texts.batches():
                for note_id, text in batch:
                    notes += 1
                    for slot in self.rules.slots(
                        note_id, text, self.finder.mentions(text)
                    ):
                        counts[slot.category][slot.entity.key][slot.status] += 1
                        yield slot

        self.sink.write(records())
        self.manifest.write(
            SlotManifest(
                slots_sha256=self.slots.sha256(),
                cohort_sha256=cohort,
                configs_sha256=configs,
                environment=environment,
                notes=notes,
                counts=counts,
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
