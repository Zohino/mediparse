"""Orchestrace inference uloženého modelu a záznam měřených nákladů."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from mediparse.application.model_inference import ModelInference
from mediparse.domain.costs import InferenceCosts

if TYPE_CHECKING:
    from mediparse.application.ports.experiment import (
        Clock,
        HardwareObserver,
        InputTable,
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
    from mediparse.domain.training import TrainingConfig

logger = logging.getLogger(__name__)


class InputTables(Protocol):
    """Vstupní tabulky podle lemmatizace a odstranění sekcí."""

    def load(self, *, strip_diagnostic_sections: bool, lemmatized: bool) -> InputTable:
        """Přepínačem lemmatized vybere lemmata; strip_diagnostic_sections řídí odstranění sekcí."""


@dataclass(frozen=True)
class ModelInferenceRun:
    """Příprava vstupů a ověření inference proti predikcím tréninku."""

    config: LoadedInput[TrainingConfig]
    tables: InputTables
    predictions: PredictionSource
    model: ModelSource
    inference: PredictionSink
    clock: Clock
    plan: LatencyPlan
    hardware: HardwareObserver
    model_file: Artifact
    costs: ManifestSink[InferenceCosts]

    def run(self) -> None:
        """Ověří soulad predikcí uloženého modelu s tréninkem a zapíše náklady."""
        config = self.config.read().value
        table = self.tables.load(
            lemmatized=config.input.lemmatized,
            strip_diagnostic_sections=config.input.strip_diagnostic_sections,
        )
        step = ModelInference(
            table=table,
            predictions=self.predictions,
            model=self.model,
            inference=self.inference,
            clock=self.clock,
            plan=self.plan,
        )
        with self.hardware.observe() as observed:
            inferred = step.run()
        self.costs.write(
            InferenceCosts(
                plan=self.plan,
                latency=inferred.latency,
                batch=inferred.batch,
                hardware=observed.hardware,
                gpu=observed.measurement(),
            ),
        )
        logger.info(
            "Uložený model %s dává stejné predikce jako trénink, predikcí: %d.",
            self.model_file.source,
            len(inferred.predictions),
        )
