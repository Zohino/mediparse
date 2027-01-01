"""Validační pacienti podle skutečného tréninku a odmítnutí cizí provenance."""

from dataclasses import replace
from typing import cast
from unittest.mock import Mock

import pytest

from mediparse.application.validation_scoring import ValidationScoring
from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.evaluation import classify_scores
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.scoring_model import ScorePrecision
from tests.manifest_support import inference_manifest, training_manifest
from tests.model_support import parsed_training_config
from tests.support import FixedArtifact, FixedInput
from tests.training_validation_support import NOTES, SHARED, training_step


def validation_step() -> tuple[ValidationScoring, Mock]:
    """Spustí trénink a vytvoří skórování nad stejným modelem a vstupy.

    Returns:
        Skórování a trenér zachycující skutečné validační texty.
    """
    training, trainer, store, _ = training_step()
    report = training.run(parsed_training_config(validation_parts=2))
    manifest = training_manifest(split_sha256=report.split_sha256).model_copy(
        update={
            "validation_parts": 2,
            "thresholds": report.thresholds,
        }
    )
    inference = inference_manifest().model_copy(
        update={
            "training_manifest_sha256": "d" * 64,
            "model_files_sha256": "e" * 64,
        }
    )
    classifier = Mock(precision=ScorePrecision.DOUBLE)
    classifier.classify.side_effect = lambda texts: classify_scores(
        store.save.call_args.args[0].scores(texts),
        report.thresholds,
    )
    return ValidationScoring(
        training=FixedInput(manifest, "d" * 64),
        inference=FixedInput(inference, "f" * 64),
        tables=Mock(
            load=Mock(
                return_value=Mock(
                    dataset_sha256=manifest.dataset_sha256,
                    lemmas_sha256=None,
                    strip=None,
                    table=Mock(read=Mock(return_value=NOTES)),
                )
            )
        ),
        split=training.split,
        partitioner=training.partitioner,
        predictions_file=FixedArtifact("predikce", manifest.predictions_sha256),
        model=Mock(load=Mock(return_value=classifier)),
        model_file=FixedArtifact("model", "e" * 64),
        scores=Mock(),
        scores_file=FixedArtifact("skóre", "f" * 64),
        environment=Mock(prepare=Mock(return_value=manifest.environment)),
        manifest=Mock(),
    ), trainer


def test_validation_matches_training_and_excludes_fit_and_test() -> None:
    """Orákulum tvoří texty, které skutečně dostal trenér jako validaci."""
    step, trainer = validation_step()
    step.run()
    fit, _, validation, _ = trainer.fit.call_args.args
    classifier = step.model.load()
    cast("Mock", classifier.classify).assert_called_once_with(validation)
    predictions = cast("Mock", step.scores).write.call_args.args[0]
    assert [(p.note_id, p.diagnosis) for p in predictions] == [
        (note.note_id, d)
        for note in NOTES
        if note.text in validation
        for d in Diagnosis
    ]
    assert {p.subject_id for p in predictions}.isdisjoint(SHARED.split.folds[0])
    assert {n.subject_id for n in NOTES if n.text in fit}.isdisjoint(
        p.subject_id for p in predictions
    )
    manifest = cast("Mock", step.manifest).write.call_args.args[0]
    assert manifest.training_manifest_sha256 == "d" * 64
    assert manifest.model_files_sha256 == "e" * 64
    assert manifest.scores_sha256 == "f" * 64
    assert manifest.validation_notes == len(validation)


@pytest.mark.parametrize("corruption", ["model", "split", "cohort", "threshold"])
def test_foreign_validation_inputs_are_refused(corruption: str) -> None:
    """Chyba nezapíše skóre ani manifest a hláška nenese identifikátory."""
    step, _ = validation_step()
    if corruption == "model":
        step = replace(step, model_file=FixedArtifact("model", "0" * 64))
    elif corruption == "split":
        shared = replace(
            SHARED,
            split=replace(SHARED.split, folds=tuple(reversed(SHARED.split.folds))),
        )
        step = replace(step, split=Mock(read=Mock(return_value=shared)))
    elif corruption == "cohort":
        corpus = step.tables.load(strip_diagnostic_sections=False, lemmatized=False)
        cast("Mock", corpus).dataset_sha256 = "0" * 64
    else:
        original = step.training.read()
        step = replace(
            step,
            training=FixedInput(
                original.value.model_copy(
                    update={"thresholds": dict.fromkeys(Diagnosis, 999.0)}
                ),
                original.sha256,
            ),
        )
    with pytest.raises(InvalidInputError) as error:
        step.run()
    assert "note_id" not in str(error.value)
    assert "subject_id" not in str(error.value)
    assert not any(n.note_id in str(error.value) for n in NOTES)
    cast("Mock", step.scores).write.assert_not_called()
    cast("Mock", step.manifest).write.assert_not_called()
