"""Ověření původu modelů a výklad na odložených zprávách."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from mediparse.application.run_table import verified_rows
from mediparse.application.trained_corpus import held_out_texts, trained_corpus
from mediparse.domain.feature_importance import (
    CANDIDATE_FEATURES,
    TOP_FEATURES,
    FeatureImportanceManifest,
    FeatureImportanceRecord,
    rank_features,
)
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.run_manifest import ensure_lineage

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mediparse.application.ports.experiment import InputTables, PredictionSource
    from mediparse.application.ports.provenance import (
        Artifact,
        EnvironmentSource,
        LoadedInput,
        ManifestSink,
    )
    from mediparse.application.run_table import EvaluatedRow
    from mediparse.domain.digest import Loaded
    from mediparse.domain.feature_importance import FoldFeatures
    from mediparse.domain.run_manifest import (
        EvaluationManifest,
        InferenceManifest,
        RunManifest,
    )

logger = logging.getLogger(__name__)


class FeatureMeasurement(Protocol):
    """Měření kandidátů jednoho modelu na zadaných textech."""

    def measure(self, texts: Sequence[str], limit: int) -> FoldFeatures:
        """Vrátí vliv kandidátů všech diagnóz."""


class FeatureImportanceSink(Protocol):
    """Zápis veřejných příznaků s původem."""

    def write(self, records: Sequence[FeatureImportanceRecord]) -> None:
        """Zapíše příznaky v pořadí vstupu."""


@dataclass(frozen=True)
class MeasuredFold:
    """Model, predikce a manifesty jednoho odloženého foldu."""

    training: LoadedInput[RunManifest]
    inference: LoadedInput[InferenceManifest]
    predictions: PredictionSource
    predictions_file: Artifact
    model_file: Artifact
    features: FeatureMeasurement


@dataclass(frozen=True)
class FeatureImportance:
    """Složení veřejného výkladu po ověření všech modelů proti evaluaci."""

    row: EvaluatedRow
    folds: Sequence[MeasuredFold]
    tables: InputTables
    sink: FeatureImportanceSink
    importance_file: Artifact
    environment: EnvironmentSource
    manifest: ManifestSink[FeatureImportanceManifest]

    def run(self) -> tuple[FeatureImportanceRecord, ...]:
        """Ověří původ, změří foldy a zapíše společné nejvlivnější příznaky.

        Returns:
            Zapsané veřejné záznamy.

        Raises:
            InvalidInputError: Počet foldů nebo původ vstupů neodpovídá evaluaci.
        """
        evaluated = verified_rows((self.row,))[0].manifest
        evaluation = evaluated.value
        trainings, model_digests = _verified_folds(self.folds, evaluation)
        measurements = tuple(
            _measure_fold(fold, training.value, self.tables)
            for fold, training in zip(self.folds, trainings, strict=True)
        )
        records = tuple(
            FeatureImportanceRecord(
                evaluation.row_id,
                ranked,
                evaluated.sha256,
                evaluation.metrics_sha256,
                evaluation.dataset_sha256,
                evaluation.split_sha256,
            )
            for ranked in rank_features(measurements, TOP_FEATURES)
        )
        self.sink.write(records)
        self.manifest.write(
            FeatureImportanceManifest(
                row_id=evaluation.row_id,
                top_features=TOP_FEATURES,
                candidate_features=CANDIDATE_FEATURES,
                evaluation_manifest_sha256=evaluated.sha256,
                dataset_sha256=evaluation.dataset_sha256,
                split_sha256=evaluation.split_sha256,
                lemmas_sha256=trainings[0].value.lemmas_sha256,
                model_files_sha256=model_digests,
                importance_sha256=self.importance_file.sha256(),
                environment=self.environment.capture(),
            )
        )
        return records


def _verified_folds(
    folds: Sequence[MeasuredFold],
    evaluation: EvaluationManifest,
) -> tuple[tuple[Loaded[RunManifest], ...], tuple[str, ...]]:
    """Ověří původ všech modelů dříve, než se načtou texty.

    Returns:
        Načtené tréninky a otisky modelů v pořadí foldů.

    Raises:
        InvalidInputError: Počet foldů nebo jejich původ neodpovídá evaluaci.
    """
    if len(folds) != len(evaluation.folds):
        msg = "Počet modelů neodpovídá počtu foldů evaluace."
        raise InvalidInputError(msg)
    trainings = tuple(fold.training.read() for fold in folds)
    model_digests = tuple(fold.model_file.sha256() for fold in folds)
    for fold, training, digest, expected in zip(
        folds, trainings, model_digests, evaluation.folds, strict=True
    ):
        ensure_lineage(
            expected,
            {"training_manifest_sha256": training.sha256},
            subject=f"Evaluace foldu {expected.fold}",
        )
        ensure_lineage(
            fold.inference.read().value,
            {
                "training_manifest_sha256": training.sha256,
                "model_files_sha256": digest,
            },
            subject=f"Manifest inference foldu {expected.fold}",
        )
    return trainings, model_digests


def _measure_fold(
    fold: MeasuredFold, training: RunManifest, tables: InputTables
) -> FoldFeatures:
    """Změří odložené texty jednoho modelu a uvolní je při návratu.

    Returns:
        Kandidáti foldu bez textů zpráv.
    """
    corpus, _ = trained_corpus(training, tables, fold.predictions_file)
    texts = held_out_texts(corpus.table, fold.predictions.read())
    measured = fold.features.measure(tuple(texts.values()), CANDIDATE_FEATURES)
    logger.info(
        "Změřen fold %d: %d zpráv, %d kandidátů.",
        training.fold,
        measured.notes,
        len(measured.features),
    )
    return measured
