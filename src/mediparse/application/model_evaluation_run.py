"""Návaznost vyhodnocení na trénink a zápis manifestu metrik."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.run_manifest import (
    EvaluatedFold,
    EvaluationManifest,
    ensure_lineage,
    ensure_row_folds,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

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
class FoldRun:
    """Manifest tréninku a artefakt predikcí jednoho foldu."""

    training: LoadedInput[RunManifest]
    predictions_file: Artifact


@dataclass(frozen=True)
class ModelEvaluationRun:
    """Kontrola původu predikcí, vyhodnocení a záznam metrik."""

    folds: Sequence[FoldRun]
    environment: EnvironmentSource
    cohort_file: Artifact
    evaluation: ModelEvaluation
    metrics_file: Artifact
    manifest: ManifestSink[EvaluationManifest]

    def run(self) -> None:
        """Ověří návaznost na trénink, vyhodnotí predikce a zapíše manifest metrik.

        Raises:
            InvalidInputError: Vstupy neodpovídají manifestu tréninku, foldy tréninku
                nejsou přesně 0..K-1 v pořadí nebo se mezi foldy liší nastavení.
        """
        environment = self.environment.capture()
        dataset_digest = self.cohort_file.sha256()
        split = self.evaluation.split.read().split
        split_digest = split.sha256()
        trainings = []
        evaluated = []
        for fold in self.folds:
            loaded = fold.training.read()
            predictions_digest = fold.predictions_file.sha256()
            try:
                ensure_lineage(
                    loaded.value,
                    {
                        "predictions_sha256": predictions_digest,
                        "dataset_sha256": dataset_digest,
                        "split_sha256": split_digest,
                    },
                    subject="Vstupy evaluace neodpovídají tréninku",
                )
            except InvalidInputError as error:
                msg = f"Manifest {loaded.source}: {error}"
                raise InvalidInputError(msg) from error
            trainings.append(loaded.value)
            evaluated.append(
                EvaluatedFold(
                    fold=loaded.value.fold,
                    training_manifest_sha256=loaded.sha256,
                    predictions_sha256=predictions_digest,
                )
            )
        row_id = ensure_row_folds(trainings, len(split.folds))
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
                row_id=row_id,
                folds=tuple(evaluated),
                dataset_sha256=dataset_digest,
                split_sha256=split_digest,
                metrics_sha256=self.metrics_file.sha256(),
                environment=environment,
            ),
        )
