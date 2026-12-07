"""Use case souhrnu smoketestu pro prezentaci metrik a ukázek."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from mediparse.synthetic.domain.smoketest_summary import demo_examples

if TYPE_CHECKING:
    from mediparse.application.ports.experiment import (
        InputTable,
        MetricsSource,
        PredictionSource,
    )
    from mediparse.domain.evaluation import DiagnosisMetrics, Prediction


@dataclass(frozen=True)
class SmoketestReport:
    """Metriky a ukázky predikcí s pravdou kohorty."""

    metrics: tuple[DiagnosisMetrics, ...]
    examples: tuple[tuple[Prediction, bool], ...]


@dataclass(frozen=True)
class SmoketestSummary:
    """Načte podklady a vybere ukázky pro souhrn smoketestu."""

    metrics: MetricsSource
    predictions: PredictionSource
    cohort: InputTable

    def run(self) -> SmoketestReport:
        """Připraví metriky a ukázky pro prezentaci.

        Returns:
            Metriky a ukázky s pozitivní zprávou před negativní.
        """
        return SmoketestReport(
            self.metrics.read(),
            demo_examples(self.predictions.read(), self.cohort.read()),
        )
