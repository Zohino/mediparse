"""Měření stejných cest, které vytvořily zveřejněné entity."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from itertools import batched, chain
from typing import TYPE_CHECKING, Protocol

from mediparse.application.entity_extraction import LinkedModelMentions, RuleMentions
from mediparse.application.mention_tagging import NOTES_PER_BATCH
from mediparse.domain.extraction_costs import (
    MINIMUM_WINDOW_SECONDS,
    ExtractionCosts,
)
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.model_mentions import NoteMentions
from mediparse.domain.run_manifest import ensure_lineage

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

    from mediparse.application.cost_measurement import CostMeasurement
    from mediparse.application.ports.corpus import NoteTexts
    from mediparse.application.ports.extraction import MentionFinder, MentionTagger
    from mediparse.application.ports.provenance import (
        Artifact,
        EnvironmentSource,
        LoadedInput,
        ManifestSink,
    )
    from mediparse.domain.digest import Loaded
    from mediparse.domain.measurement_protocol import MeasurementProtocol
    from mediparse.domain.model_mentions import MentionManifest, NerConfig
    from mediparse.domain.note_slots import NoteSlot, SlotManifest, SlotRules
    from mediparse.domain.representation import Device

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _MemoryTexts:
    notes: Sequence[tuple[str, str]]

    def batches(self) -> Iterator[Sequence[tuple[str, str]]]:
        yield self.notes


@dataclass(frozen=True)
class _MemoryMentions:
    notes: Sequence[tuple[str, str]]
    tagger: MentionTagger

    def read(self) -> Iterator[NoteMentions]:
        for batch in batched(self.notes, NOTES_PER_BATCH, strict=False):
            tagged = self.tagger.tag([text for _, text in batch])
            for (note_id, _), mentions in zip(batch, tagged, strict=True):
                yield NoteMentions(note_id, mentions)


@dataclass(frozen=True)
class ExtractionPath:
    """Celá cesta v paměti se společným převodem na entity."""

    rules: SlotRules
    search: MentionFinder
    tagger: MentionTagger | None

    def slots(self, notes: Sequence[tuple[str, str]]) -> list[NoteSlot]:
        """Vyhledá nebo označí zmínky a složí stejné řádky jako extrakce.

        Returns:
            Entity v pořadí zpráv.
        """
        texts = _MemoryTexts(notes)
        source = (
            RuleMentions(texts, self.search)
            if self.tagger is None
            else LinkedModelMentions(
                texts, _MemoryMentions(notes, self.tagger), self.search
            )
        )
        return [
            slot
            for found in source.notes()
            for slot in self.rules.slots(
                found.note_id, found.text, found.terms, found.mentions
            )
        ]


class PathSource(Protocol):
    """Odložené načtení pravidel, hledání a případně modelu."""

    def load(self) -> ExtractionPath:
        """Načte celou cestu bez čtení kohorty."""


@dataclass(frozen=True)
class MeasuredModel:
    """Společně zadaný model, původ jeho nálezů a dávka vět."""

    config: Loaded[NerConfig]
    manifest: LoadedInput[MentionManifest]
    sentence_batch: int
    single_note_sentence_batch: int


@dataclass(frozen=True, kw_only=True)
class ExtractionCostsRun:
    """Ověření původu a měření společného vzorku kohorty."""

    method: str
    device: Device
    measurement: CostMeasurement
    protocol: Loaded[MeasurementProtocol]
    cohort: Artifact
    configs: Mapping[str, Artifact]
    slots_manifest: LoadedInput[SlotManifest]
    texts: NoteTexts
    source: PathSource
    environment: EnvironmentSource
    sink: ManifestSink[ExtractionCosts]
    model: MeasuredModel | None = None

    def run(self) -> None:
        """Ověří otisky před čtením textů a načtením měřené cesty.

        Raises:
            InvalidInputError: Původ nesouhlasí nebo je kohorta prázdná.
        """
        cohort = self.cohort.sha256()
        configs = {key: artifact.sha256() for key, artifact in self.configs.items()}
        slots, mentions = self._verify_lineage(cohort, configs)
        notes = self._sample_notes(slots.value.notes)
        environment = self.environment.capture()
        path, cold = self.measurement.cold_start(
            self.source.load, lambda path, note: path.slots([note]), notes[0]
        )
        latency, batch, observed = self.measurement.warm(
            path.slots, notes, minimum_seconds=MINIMUM_WINDOW_SECONDS
        )
        self.sink.write(
            ExtractionCosts(
                method=self.method,
                device=self.device,
                threads=self.measurement.thread_count,
                plan=self.measurement.plan,
                minimum_window_seconds=MINIMUM_WINDOW_SECONDS,
                notes_per_batch=NOTES_PER_BATCH if self.model else None,
                sentence_batch=self.model.sentence_batch if self.model else None,
                single_note_sentence_batch=self.model.single_note_sentence_batch
                if self.model
                else None,
                cold_start=cold,
                latency=latency,
                batch=batch,
                gpu=observed.measurement(),
                hardware=observed.hardware,
                environment=environment,
                cohort_sha256=cohort,
                configs_sha256=configs,
                protocol_sha256=self.protocol.sha256,
                slots_manifest_sha256=slots.sha256,
                mentions_manifest_sha256=mentions.sha256 if mentions else None,
            )
        )
        if not self.protocol.value.is_reference_machine(observed.hardware):
            logger.warning("Extrakce neběží na referenčním stroji protokolu měření.")
        logger.info(
            "Změřena cesta %s na %s: %d zpráv vzorku.",
            self.method,
            self.device,
            len(notes),
        )

    def _verify_lineage(
        self,
        cohort: str,
        configs: Mapping[str, str],
    ) -> tuple[Loaded[SlotManifest], Loaded[MentionManifest] | None]:
        slots = self.slots_manifest.read()
        ensure_lineage(
            slots.value,
            {"cohort_sha256": cohort, "configs_sha256": configs},
            subject="Manifest extrakce",
        )
        slots.value.ensure_method(self.method)
        if self.model is None:
            return slots, None
        mentions = self.model.manifest.read()
        ensure_lineage(
            mentions.value,
            {
                "cohort_sha256": cohort,
                "config_sha256": self.model.config.sha256,
                "model": self.model.config.value.models[self.method],
                "sentences": self.model.config.value.sentences,
                "mentions_sha256": slots.value.mentions_sha256,
            },
            subject="Manifest nálezů",
        )
        return slots, mentions

    def _sample_notes(self, count: int) -> list[tuple[str, str]]:
        indices = set(
            self.measurement.sample(
                range(count),
                self.measurement.plan.samples,
                self.measurement.plan.seed,
            )
        )
        notes = [
            note
            for index, note in enumerate(chain.from_iterable(self.texts.batches()))
            if index in indices
        ]
        if not notes or len(notes) != len(indices):
            msg = "Počet zpráv kohorty neodpovídá vzorku manifestu extrakce."
            raise InvalidInputError(msg)
        return notes
