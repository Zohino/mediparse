"""Označení souvislých dílů kohorty a složení nálezů s provenancí."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from itertools import batched, chain
from typing import TYPE_CHECKING, Final, Protocol

from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.model_mentions import MentionManifest, MentionType, NoteMentions

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from mediparse.application.ports.corpus import (
        NoteMentionsSink,
        NoteMentionsSource,
        NoteRows,
    )
    from mediparse.application.ports.provenance import (
        Artifact,
        EnvironmentSource,
        ManifestSink,
    )
    from mediparse.domain.model_mentions import ModelMention, NerModel
    from mediparse.domain.shard import Shard

logger = logging.getLogger(__name__)

# Dvacet zpráv v dávce zkrátilo inferenci v sondě 6 oproti běhu po zprávách.
NOTES_PER_BATCH: Final = 20


class MentionTagger(Protocol):
    """Označování dávek zpráv v pořadí vstupu."""

    def tag(self, texts: Sequence[str]) -> list[tuple[ModelMention, ...]]:
        """Vrátí seřazené nálezy každého vstupního textu."""


@dataclass(frozen=True)
class ShardTagging:
    """Označení jednoho dílu v dávkách po dvaceti zprávách."""

    shard: Shard
    source: NoteRows
    tagger: MentionTagger
    sink: NoteMentionsSink

    def run(self) -> None:
        """Zapíše i zprávy bez nálezů a zaloguje agregované počty."""
        rows = self.shard.rows(self.source.count())
        count = 0

        def notes() -> Iterator[NoteMentions]:
            nonlocal count
            for batch in batched(
                self.source.stream_rows(rows), NOTES_PER_BATCH, strict=False
            ):
                tagged = self.tagger.tag([note.text for note in batch])
                for note, mentions in zip(batch, tagged, strict=True):
                    count += len(mentions)
                    yield NoteMentions(note.note_id, mentions)

        self.sink.write(notes())
        logger.info(
            "Díl %d z %d: označeno %d zpráv, %d nálezů.",
            self.shard.index,
            self.shard.count,
            len(rows),
            count,
        )


@dataclass(frozen=True, kw_only=True)
class MentionAssembly:
    """Složení nálezů a veřejného manifestu bez čtení slovníku."""

    cohort: NoteRows
    parts: tuple[NoteMentionsSource, ...]
    sink: NoteMentionsSink
    cohort_file: Artifact
    mentions_file: Artifact
    config_file: Artifact
    model: NerModel
    sentences: NerModel
    environment: EnvironmentSource
    manifest: ManifestSink[MentionManifest]

    def run(self) -> None:
        """Složí zprávy v pořadí dílů a ověří úplnost kohorty.

        Raises:
            InvalidInputError: Počet zpráv neodpovídá neprázdné kohortě.
        """
        count = 0
        counts = dict.fromkeys(MentionType, 0)

        def notes() -> Iterator[NoteMentions]:
            nonlocal count
            for note in chain.from_iterable(part.read() for part in self.parts):
                count += 1
                for mention in note.mentions:
                    counts[mention.mention_type] += 1
                yield note

        self.sink.write(notes())
        if count < 1 or count != self.cohort.count():
            msg = "Počet zpráv složených dílů neodpovídá neprázdné kohortě."
            raise InvalidInputError(msg)
        self.manifest.write(
            MentionManifest(
                mentions_sha256=self.mentions_file.sha256(),
                cohort_sha256=self.cohort_file.sha256(),
                config_sha256=self.config_file.sha256(),
                model=self.model,
                sentences=self.sentences,
                environment=self.environment.capture(),
                notes=count,
                shards=len(self.parts),
                counts=counts,
            )
        )
        logger.info(
            "Složeno %d zpráv z %d dílů; nálezy: %s.", count, len(self.parts), counts
        )
