"""Sdílené ověření původu predikcí a příslušnosti ke kohortě."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from mediparse.application.run_table import verified_rows
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.run_manifest import ensure_lineage

if TYPE_CHECKING:
    from collections.abc import Container, Sequence

    from mediparse.application.ports.experiment import PredictionSource
    from mediparse.application.ports.provenance import Artifact
    from mediparse.application.run_table import EvaluatedRow, VerifiedRow
    from mediparse.domain.evaluation import Prediction


@dataclass(frozen=True)
class PredictionFile:
    """Predikce foldu a soubor k ověření jejich původu."""

    source: PredictionSource
    file: Artifact


@dataclass(frozen=True)
class PredictedRow:
    """Evaluace a predikce jednoho hlavního řádku matice."""

    evaluated: EvaluatedRow
    predictions: Sequence[PredictionFile]


def verified_predictions(
    rows: Sequence[PredictedRow], cohort: Artifact
) -> tuple[VerifiedRow, ...]:
    """Ověří evaluace i otisky predikcí.

    Returns:
        Ověřené řádky v pořadí vstupů.
    """
    verified = verified_rows(tuple(row.evaluated for row in rows))
    for row, evaluated in zip(rows, verified, strict=True):
        _verify_predictions(row, evaluated, cohort)
    return verified


def known_predictions(
    file: PredictionFile, known: Container[str]
) -> tuple[Prediction, ...]:
    """Načte predikce a ověří jejich příslušnost ke kohortě.

    Returns:
        Predikce souboru.

    Raises:
        InvalidInputError: Predikce odkazuje na zprávu mimo kohortu.
    """
    predictions = file.source.read()
    missing = sum(prediction.note_id not in known for prediction in predictions)
    if missing:
        msg = f"Počet predikcí bez zprávy v kohortě: {missing}."
        raise InvalidInputError(msg)
    return predictions


def _verify_predictions(
    row: PredictedRow, evaluated: VerifiedRow, cohort: Artifact
) -> None:
    manifest = evaluated.manifest.value
    if len(row.predictions) != len(manifest.folds):
        msg = "Počet souborů predikcí neodpovídá počtu foldů evaluace."
        raise InvalidInputError(msg)
    ensure_lineage(manifest, {"dataset_sha256": cohort.sha256()}, subject=cohort.source)
    for prediction, fold in zip(row.predictions, manifest.folds, strict=True):
        ensure_lineage(
            fold,
            {"predictions_sha256": prediction.file.sha256()},
            subject=prediction.file.source,
        )
