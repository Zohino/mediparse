"""Opakované skórování validačních pacientů uloženým modelem."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mediparse.application.trained_corpus import trained_corpus
from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.evaluation import Prediction
from mediparse.domain.run_manifest import ensure_lineage
from mediparse.domain.split import inner_validation
from mediparse.domain.validation_scoring import (
    ValidationManifest,
    ensure_validation_thresholds,
)

if TYPE_CHECKING:
    from mediparse.application.ports.experiment import (
        InputTables,
        ModelSource,
        PatientPartitioner,
        PredictionSink,
        SplitSource,
    )
    from mediparse.application.ports.provenance import (
        Artifact,
        EnvironmentPreparation,
        LoadedInput,
        ManifestSink,
    )
    from mediparse.domain.run_manifest import InferenceManifest, RunManifest

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ValidationScoring:
    """Ověření vstupů tréninku a skórování jeho validační části."""

    training: LoadedInput[RunManifest]
    inference: LoadedInput[InferenceManifest]
    tables: InputTables
    split: SplitSource
    partitioner: PatientPartitioner
    predictions_file: Artifact
    model: ModelSource
    model_file: Artifact
    scores: PredictionSink
    scores_file: Artifact
    environment: EnvironmentPreparation[RunManifest]
    manifest: ManifestSink[ValidationManifest]

    def run(self) -> None:
        """Ověří původ, vybere validaci a zapíše skóre i manifest."""
        training = self.training.read()
        corpus, _ = trained_corpus(training.value, self.tables, self.predictions_file)
        model_digest = self.model_file.sha256()
        ensure_lineage(
            self.inference.read().value,
            {
                "training_manifest_sha256": training.sha256,
                "model_files_sha256": model_digest,
            },
            subject="Inference neodpovídá tréninku",
        )
        shared = self.split.read()
        split_digest = shared.split.sha256()
        ensure_lineage(
            training.value,
            {"split_sha256": split_digest},
            subject="Split neodpovídá tréninku",
        )
        train = shared.split.holdout(corpus.table.read(), training.value.fold).train
        _, validation = inner_validation(
            train,
            training.value.validation_parts,
            training.value.seed,
            self.partitioner.partition,
        )
        environment = self.environment.prepare(training.value)
        model = self.model.load()
        classified = model.classify([note.text for note in validation])
        ensure_validation_thresholds(
            {d: tuple(item[d].score for item in classified) for d in Diagnosis},
            training.value.thresholds,
            model.precision,
        )
        predictions = [
            Prediction(
                training.value.row_id,
                training.value.fold,
                note.note_id,
                note.subject_id,
                d,
                item[d].predicted,
                item[d].score,
            )
            for note, item in zip(validation, classified, strict=True)
            for d in Diagnosis
        ]
        self.scores.write(predictions)
        self.manifest.write(
            ValidationManifest(
                training_manifest_sha256=training.sha256,
                model_files_sha256=model_digest,
                dataset_sha256=corpus.dataset_sha256,
                split_sha256=split_digest,
                lemmas_sha256=corpus.lemmas_sha256,
                scores_sha256=self.scores_file.sha256(),
                validation_notes=len(validation),
                environment=environment,
            )
        )
        logger.info("Zapsána validační skóre: %d zpráv.", len(validation))
