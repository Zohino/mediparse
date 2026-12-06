"""Bezstavová lemmatizace dílů a složení s úplnou provenancí."""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from itertools import chain
from typing import TYPE_CHECKING

from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.lemmatization import LemmatizationManifest

if TYPE_CHECKING:
    from collections.abc import Iterator

    from mediparse.application.ports.corpus import (
        Lemmatizer,
        NoteRows,
        NoteSink,
        NoteStream,
    )
    from mediparse.application.ports.provenance import (
        Artifact,
        EnvironmentSource,
        ManifestSink,
    )
    from mediparse.domain.input_note import InputNote
    from mediparse.domain.language import Language
    from mediparse.domain.lemmatization import Shard

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ShardLemmatization:
    """Transformace jednoho souvislého dílu kohorty."""

    language: Language
    shard: Shard
    source: NoteRows
    lemmatizer: Lemmatizer
    sink: NoteSink

    def run(self) -> None:
        """Zapíše lemmata zvoleného úseku bez změny identity a labelů."""
        rows = self.shard.rows(self.source.count())
        self.sink.write(self._notes(rows))
        logger.info(
            "Díl %d z %d: zlemmatizováno %d zpráv jazyka %s.",
            self.shard.index,
            self.shard.count,
            len(rows),
            self.language,
        )

    def _notes(self, rows: range) -> Iterator[InputNote]:
        for note in self.source.stream_rows(rows):
            if note.language is not self.language:
                msg = f"Tabulka obsahuje zprávu v jazyce {note.language}, krok lemmatizuje jazyk {self.language}."
                raise InvalidInputError(msg)
            yield replace(note, text=self.lemmatizer.lemmatize(note.text))


@dataclass(frozen=True)
class LemmaAssembly:
    """Proudové složení dílů a ověření úplnosti před zápisem manifestu."""

    language: Language
    cohort: NoteRows
    parts: tuple[NoteStream, ...]
    sink: NoteSink
    source_file: Artifact
    corpus_file: Artifact
    tagger: Artifact
    tagger_name: str
    lowercase: bool
    tag_negation: bool
    environment: EnvironmentSource
    manifest: ManifestSink[LemmatizationManifest]

    def run(self) -> None:
        """Složí zprávy v pořadí dílů a zapíše otisky i počty.

        Raises:
            InvalidInputError: Počet zpráv neodpovídá neprázdné kohortě.
        """
        count = 0

        def notes() -> Iterator[InputNote]:
            nonlocal count
            for note in chain.from_iterable(part.stream() for part in self.parts):
                count += 1
                yield note

        self.sink.write(notes())
        if count < 1 or count != self.cohort.count():
            msg = "Počet zpráv složených dílů neodpovídá neprázdné kohortě."
            raise InvalidInputError(msg)
        self.manifest.write(
            LemmatizationManifest(
                language=self.language,
                source_sha256=self.source_file.sha256(),
                corpus_sha256=self.corpus_file.sha256(),
                tagger=self.tagger_name,
                tagger_sha256=self.tagger.sha256(),
                lowercase=self.lowercase,
                tag_negation=self.tag_negation,
                notes=count,
                shards=len(self.parts),
                environment=self.environment.capture(),
            )
        )
        logger.info(
            "Složeno %d zpráv jazyka %s z %d dílů.",
            count,
            self.language,
            len(self.parts),
        )
