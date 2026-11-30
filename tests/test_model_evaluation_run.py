"""Návaznost vyhodnocení se kontroluje bez skutečných adaptérů."""

from unittest.mock import Mock

import pytest

from mediparse.application.model_evaluation import ModelEvaluation
from mediparse.application.model_evaluation_run import ModelEvaluationRun
from mediparse.domain.inputs import InvalidInputError
from tests.manifest_support import training_manifest
from tests.pilot_support import Source
from tests.support import FixedArtifact, FixedInput


def test_changed_digest_stops_before_prediction_read_and_manifest() -> None:
    """Jiný otisk predikcí zastaví evaluaci a hláška jmenuje načtený manifest."""
    training = training_manifest(split_sha256=Source().read().split.sha256())
    predictions, table, metrics, manifest = Mock(), Mock(), Mock(), Mock()
    evaluation = ModelEvaluation(predictions, table, Source(), Mock(), metrics)
    step = ModelEvaluationRun(
        training=FixedInput(training, source="trénink.json"),
        environment=Mock(capture=Mock(return_value=training.environment)),
        predictions_file=FixedArtifact(digest="f" * 64),
        cohort_file=FixedArtifact(digest=training.dataset_sha256),
        evaluation=evaluation,
        metrics_file=FixedArtifact(),
        manifest=manifest,
    )

    with pytest.raises(InvalidInputError, match=r"^Manifest trénink\.json: "):
        step.run()

    predictions.read.assert_not_called()
    table.read.assert_not_called()
    metrics.write.assert_not_called()
    manifest.write.assert_not_called()
