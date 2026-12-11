"""Orchestrace inference uloženého modelu a záznam měřených nákladů."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from mediparse.application.model_inference import ModelInference
from mediparse.domain.costs import InferenceCosts
from mediparse.domain.inputs import InvalidInputError

if TYPE_CHECKING:
    from collections.abc import Callable
    from random import Random

    from mediparse.application.ports.experiment import (
        Clock,
        HardwareObserver,
        InputTable,
        MeasurementThreads,
        ModelSource,
        PredictionSink,
        PredictionSource,
    )
    from mediparse.application.ports.provenance import (
        Artifact,
        LoadedInput,
        ManifestSink,
    )
    from mediparse.domain.costs import LatencyPlan
    from mediparse.domain.run_manifest import RunManifest

logger = logging.getLogger(__name__)


class InputTables(Protocol):
    """Vstupní tabulky podle lemmatizace a odstranění sekcí."""

    def load(self, *, strip_diagnostic_sections: bool, lemmatized: bool) -> InputTable:
        """Přepínačem lemmatized vybere lemmata; strip_diagnostic_sections řídí odstranění sekcí."""


@dataclass(frozen=True)
class ModelInferenceRun:
    """Příprava vstupů a ověření inference proti predikcím tréninku."""

    manifest: LoadedInput[RunManifest]
    predictions_file: Artifact
    tables: InputTables
    predictions: PredictionSource
    model: ModelSource
    inference: PredictionSink
    clock: Clock
    plan: LatencyPlan
    hardware: HardwareObserver
    cpu_clock: Clock
    threads: MeasurementThreads
    thread_count: int
    random_source: Callable[[int], Random]
    model_file: Artifact
    costs: ManifestSink[InferenceCosts]

    def run(self) -> None:
        """Ověří soulad predikcí uloženého modelu s tréninkem a zapíše náklady.

        Raises:
            InvalidInputError: Otisk predikcí neodpovídá manifestu tréninku.
        """
        manifest = self.manifest.read().value
        if manifest.predictions_sha256 != self.predictions_file.sha256():
            msg = "Manifest tréninku neodpovídá predictions_sha256 inference."
            raise InvalidInputError(msg)
        table = self.tables.load(
            lemmatized=manifest.input.lemmatized,
            strip_diagnostic_sections=manifest.input.strip_diagnostic_sections,
        )
        step = ModelInference(
            table=table,
            predictions=self.predictions,
            model=self.model,
            inference=self.inference,
            clock=self.clock,
            plan=self.plan,
            hardware=self.hardware,
            cpu_clock=self.cpu_clock,
            threads=self.threads,
            thread_count=self.thread_count,
            random_source=self.random_source,
        )
        inferred = step.run()
        self.costs.write(
            InferenceCosts(
                plan=self.plan,
                threads=self.thread_count,
                latency=inferred.latency,
                batch=inferred.batch,
                hardware=inferred.hardware,
                gpu=inferred.gpu,
            ),
        )
        logger.info(
            "Uložený model %s dává stejné predikce jako trénink, predikcí: %d.",
            self.model_file.source,
            len(inferred.predictions),
        )
