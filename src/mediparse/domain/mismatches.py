"""Počty rozhodnutí zprávy a diagnózy odlišných od ICD."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mediparse.domain.evaluation import DiagnosisMetrics


@dataclass(frozen=True)
class Mismatches:
    """Celočíselné součty FN a FP přes diagnózy nad stejnými zprávami."""

    notes: int
    false_negatives: int
    false_positives: int

    @property
    def false_negatives_per_note(self) -> float:
        """Vrátí počet FN na zprávu."""
        return self.false_negatives / self.notes

    @property
    def false_positives_per_note(self) -> float:
        """Vrátí počet FP na zprávu."""
        return self.false_positives / self.notes

    @property
    def total_per_note(self) -> float:
        """Vrátí počet všech odlišných rozhodnutí vůči ICD na zprávu."""
        return (self.false_negatives + self.false_positives) / self.notes


def count_mismatches(metrics: Sequence[DiagnosisMetrics]) -> Mismatches:
    """Obnoví celé počty FN a FP před sečtením přes diagnózy.

    Returns:
        Počty nad společným testem zaručeným evaluací.
    """
    # Zaokrouhlení před součtem zabrání falešnému rozdílu stejných počtů FN.
    false_negatives = sum(
        round((1 - metric.decision.recall) * metric.test_positives)
        for metric in metrics
    )
    total = sum(
        round((1 - metric.decision.accuracy) * metric.test_notes) for metric in metrics
    )
    return Mismatches(metrics[0].test_notes, false_negatives, total - false_negatives)
