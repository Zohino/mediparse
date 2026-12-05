"""Ověření vazby českého korpusu a zápis veřejné provenance."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from mediparse.domain.run_manifest import TranslationCorpusManifest
from mediparse.domain.translation_corpus import corpus_summary
from mediparse.domain.translation_run import translation_usage

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

    from mediparse.application.ports.provenance import (
        Artifact,
        EnvironmentSource,
        ManifestSink,
    )
    from mediparse.domain.input_note import InputNote
    from mediparse.domain.translation_corpus import PlannedNote
    from mediparse.domain.translation_plan import PlanHeader
    from mediparse.domain.translation_run import TranslationBatch, TranslationRunLine


class TranslatedPlan(Protocol):
    """Pracovní adresář sebraného překladu."""

    def header(self) -> PlanHeader:
        """Vrátí nastavení překladu."""

    def notes(self) -> Iterator[PlannedNote]:
        """Čte skupiny plánu s výstupy po zprávách."""

    def quarantine(self) -> Mapping[str, Mapping[str, Sequence[str]]]:
        """Vrátí vady zpráv v karanténě."""

    def runs(self) -> tuple[TranslationRunLine, ...]:
        """Vrátí všechny běhy včetně přepsaných výstupů."""

    def batches(self) -> tuple[TranslationBatch, ...]:
        """Vrátí měření všech dávek."""

    def requests_sha256(self) -> str:
        """Vrátí otisk plánu."""

    def outputs_sha256(self) -> str:
        """Vrátí otisk seznamu souborů výstupů."""


class NoteStream(Protocol):
    """Proud zpráv kohorty s labely."""

    def stream(self) -> Iterator[InputNote]:
        """Čte zprávy v pořadí souboru."""


@dataclass(frozen=True)
class TranslationCorpusProvenance:
    """Ověření korpusu před zachycením prostředí a zápisem manifestu."""

    plan: TranslatedPlan
    english: NoteStream
    czech: NoteStream
    source: Artifact
    corpus: Artifact
    environment: EnvironmentSource
    manifest: ManifestSink[TranslationCorpusManifest]

    def run(self) -> None:
        """Ověří vstupy a zapíše pouze platnou provenanci s agregáty."""
        header = self.plan.header()
        runs = self.plan.runs()
        usage = translation_usage(runs, self.plan.batches())
        summary = corpus_summary(
            self.plan.notes(),
            self.english.stream(),
            self.czech.stream(),
            self.plan.quarantine(),
            frozenset(run.started for run in runs),
            usage,
            header.masking,
        )
        environment = self.environment.capture()
        self.manifest.write(
            TranslationCorpusManifest(
                setup=header,
                requests_sha256=self.plan.requests_sha256(),
                outputs_sha256=self.plan.outputs_sha256(),
                source_sha256=self.source.sha256(),
                corpus_sha256=self.corpus.sha256(),
                translation_runs=runs,
                summary=summary,
                environment=environment,
            )
        )
