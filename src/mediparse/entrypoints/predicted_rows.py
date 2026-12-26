"""Společné složení adaptérů evaluace a predikcí."""

from __future__ import annotations

from itertools import batched
from typing import TYPE_CHECKING

from mediparse.application.predicted_rows import PredictedRow, PredictionFile
from mediparse.application.run_table import EvaluatedRow
from mediparse.infrastructure.file_digest import FileArtifact, LoadedFile
from mediparse.infrastructure.metrics_table import ParquetMetricsTable
from mediparse.infrastructure.prediction_table import ParquetPredictionTable
from mediparse.infrastructure.run_manifest_file import load_evaluation_manifest

if TYPE_CHECKING:
    from pathlib import Path


def predicted_rows(
    *,
    predictions: tuple[Path, ...],
    metrics: tuple[Path, ...],
    evaluations: tuple[Path, ...],
    folds: int,
) -> tuple[PredictedRow, ...]:
    """Složí adaptéry v pořadí řádků a foldů.

    Returns:
        Evaluace s příslušnými soubory predikcí.
    """
    return tuple(
        PredictedRow(
            EvaluatedRow(
                LoadedFile(evaluation, load_evaluation_manifest),
                ParquetMetricsTable(metrics),
                FileArtifact(metrics),
            ),
            tuple(
                PredictionFile(ParquetPredictionTable(path), FileArtifact(path))
                for path in predictions
            ),
        )
        for metrics, evaluation, predictions in zip(
            metrics,
            evaluations,
            batched(predictions, folds, strict=True),
            strict=True,
        )
    )
