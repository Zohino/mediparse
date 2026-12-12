"""Návaznost každého foldu evaluace bez skutečných adaptérů."""

from typing import cast
from unittest.mock import Mock

import pytest

from mediparse.application.model_evaluation_run import FoldRun, ModelEvaluationRun
from mediparse.domain.inputs import InvalidInputError
from tests.manifest_support import training_manifest
from tests.pilot_support import Source
from tests.support import FixedArtifact, FixedInput


def _step(*, changed: bool = False) -> ModelEvaluationRun:
    training = training_manifest(split_sha256=Source().read().split.sha256())
    folds = tuple(
        FoldRun(
            FixedInput(
                training.model_copy(update={"fold": k}),
                sha256=str(k) * 64,
                source=f"fold-{k}.json",
            ),
            FixedArtifact(
                digest="f" * 64 if changed and k == 1 else training.predictions_sha256
            ),
        )
        for k in range(2)
    )
    return ModelEvaluationRun(
        folds=folds,
        environment=Mock(capture=Mock(return_value=training.environment)),
        cohort_file=FixedArtifact(digest=training.dataset_sha256),
        evaluation=Mock(split=Source(), run=Mock(return_value=())),
        metrics_file=FixedArtifact(),
        manifest=Mock(),
    )


def test_lineage_of_each_fold() -> None:
    """Neshoda druhého foldu zastaví evaluaci a jmenuje jeho manifest."""
    step = _step(changed=True)
    with pytest.raises(
        InvalidInputError,
        match=r"^Manifest fold-1\.json: Vstupy evaluace neodpovídají tréninku: predictions_sha256\.$",
    ):
        step.run()
    cast("Mock", step.evaluation).run.assert_not_called()
    cast("Mock", step.manifest).write.assert_not_called()


def test_manifest_lists_folds() -> None:
    """Zapsaný manifest drží otisky obou foldů v pořadí."""
    step = _step()
    step.run()
    manifest = cast("Mock", step.manifest).write.call_args.args[0]
    assert [
        (f.fold, f.training_manifest_sha256, f.predictions_sha256)
        for f in manifest.folds
    ] == [(0, "0" * 64, "a" * 64), (1, "1" * 64, "a" * 64)]
