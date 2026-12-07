"""Návaznost vyhodnocení na trénink a zápis manifestu metrik."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.run_manifest import EvaluationManifest, ensure_training_lineage

if TYPE_CHECKING:
    from mediparse.application.model_evaluation import ModelEvaluation
    from mediparse.application.ports.provenance import (
        Artifact,
        EnvironmentSource,
        LoadedInput,
        ManifestSink,
    )
    from mediparse.domain.run_manifest import RunManifest

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelEvaluationRun:
    """Kontrola původu predikcí, vyhodnocení a záznam metrik."""

    training: LoadedInput[RunManifest]
    environment: EnvironmentSource
    predictions_file: Artifact
    cohort_file: Artifact
    evaluation: ModelEvaluation
    metrics_file: Artifact
    manifest: ManifestSink[EvaluationManifest]

    def run(self) -> None:
        """Ověří návaznost na trénink, vyhodnotí predikce a zapíše manifest metrik.

        Raises:
            InvalidInputError: Vstupy neodpovídají manifestu tréninku.
        """
        loaded = self.training.read()
        training = loaded.value
        environment = self.environment.capture()
        predictions_digest = self.predictions_file.sha256()
        dataset_digest = self.cohort_file.sha256()
        split_digest = self.evaluation.split.read().split.sha256()
        try:
            ensure_training_lineage(
                training,
                predictions_sha256=predictions_digest,
                dataset_sha256=dataset_digest,
                split_sha256=split_digest,
            )
        except InvalidInputError as error:
            msg = f"Manifest {loaded.source}: {error}"
            raise InvalidInputError(msg) from error
        for item in self.evaluation.run():
            logger.info(
                "Řádek %s, diagnóza %s: F1 %.3f, ROC-AUC %.3f ± %.3f, PR-AUC %.3f ± %.3f na %d zprávách.",
                item.row_id,
                item.diagnosis,
                item.decision.f1,
                item.roc_auc.mean,
                item.roc_auc.sd,
                item.pr_auc.mean,
                item.pr_auc.sd,
                item.test_notes,
            )
        self.manifest.write(
            EvaluationManifest(
                row_id=training.row_id,
                training_manifest_sha256=loaded.sha256,
                predictions_sha256=predictions_digest,
                dataset_sha256=dataset_digest,
                split_sha256=split_digest,
                metrics_sha256=self.metrics_file.sha256(),
                environment=environment,
            ),
        )
