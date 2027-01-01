"""Orchestrace pilotu transformeru a jeho provenance."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from mediparse.application.language_table import LanguageTable
from mediparse.application.transformer_pilot import TransformerPilot
from mediparse.domain.language import Language
from mediparse.domain.run_manifest import TransformerPilotManifest

if TYPE_CHECKING:
    from collections.abc import Callable

    from mediparse.application.ports.experiment import (
        Clock,
        HardwareObserver,
        ModelCorpora,
        PatientPartitioner,
        PilotSink,
        PilotTrainer,
    )
    from mediparse.application.ports.provenance import (
        Artifact,
        EnvironmentPreparation,
        LoadedInput,
        ManifestSink,
    )
    from mediparse.domain.seed import Seed
    from mediparse.domain.transformer_pilot import TransformerPilotConfig


@dataclass(frozen=True)
class TransformerPilotRun:
    """Příprava pilotu, výpočet a záznam běhu."""

    config: LoadedInput[TransformerPilotConfig]
    environments: EnvironmentPreparation[TransformerPilotConfig]
    corpora: ModelCorpora
    hardware: HardwareObserver
    partitioner: PatientPartitioner
    trainers: Callable[[Seed], PilotTrainer]
    sink: PilotSink
    clock: Clock
    results: Artifact
    manifest: ManifestSink[TransformerPilotManifest]

    def run(self) -> None:
        """Provede pilot a zapíše jeho manifest."""
        loaded = self.config.read()
        config = loaded.value
        environment = self.environments.prepare(config)
        corpus = self.corpora.load(
            language=Language.EN,
            lemmatized=False,
            strip_diagnostic_sections=config.strip_diagnostic_sections,
        )
        with self.hardware.observe() as observed:
            report = TransformerPilot(
                table=LanguageTable(corpus.table, Language.EN),
                split=corpus.split,
                partitioner=self.partitioner,
                trainer=self.trainers(config.seed),
                sink=self.sink,
                clock=self.clock,
            ).run(config)
        self.manifest.write(
            TransformerPilotManifest(
                encoders=tuple(variant.encoder for variant in config.runs),
                dataset_sha256=corpus.dataset_sha256,
                config_sha256=loaded.sha256,
                split_seed=report.split_config.seed,
                split_folds=report.split_config.folds,
                split_sha256=report.split_sha256,
                seed=config.seed,
                seconds=report.seconds,
                sample_notes=report.sample_notes,
                sample_patients=report.sample_patients,
                development_notes=report.development_notes,
                development_patients=report.development_patients,
                results_sha256=self.results.sha256(),
                diagnostic_strip=corpus.strip,
                environment=environment,
                hardware=observed.hardware,
            ),
        )
