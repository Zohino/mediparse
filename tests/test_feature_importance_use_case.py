"""Odložené texty a kontrola původu před zveřejněním příznaků."""

from __future__ import annotations

from dataclasses import replace
from typing import cast
from unittest.mock import Mock

import pytest

from mediparse.application.feature_importance import FeatureImportance, MeasuredFold
from mediparse.application.ports.experiment import NoteCorpus
from mediparse.application.run_table import EvaluatedRow
from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.evaluation import Prediction
from mediparse.domain.feature_importance import (
    FeatureImportanceManifest,
    FeatureInfluence,
    FoldFeatures,
)
from mediparse.domain.input_note import InputNote
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.language import Language
from mediparse.domain.run_manifest import EvaluatedFold
from tests.manifest_support import (
    METRIC_ROWS,
    evaluation_manifest,
    inference_manifest,
    training_manifest,
)
from tests.support import FixedArtifact, FixedInput


def importance_step() -> FeatureImportance:
    """Složí dva foldy a korpus se třetí nepoužitou zprávou.

    Returns:
        Use case s paměťovými porty a syntetickými texty.
    """
    evaluation = evaluation_manifest()
    notes = tuple(
        InputNote(f"{i}-DS-1", i, Language.EN, f"Synthetic text {i}.", frozenset())
        for i in (1, 2, 3)
    )
    folds = []
    evaluated_folds = []
    for index in range(2):
        training = training_manifest(row_id="smoketest")
        training = training.model_copy(
            update={
                "fold": index,
                "input": training.input.model_copy(update={"lemmatized": True}),
                "lemmas_sha256": "9" * 64,
            }
        )
        training_digest = str(index + 1) * 64
        model_digest = str(index + 3) * 64
        evaluated_folds.append(
            EvaluatedFold(
                fold=index,
                training_manifest_sha256=training_digest,
                predictions_sha256=training.predictions_sha256,
            )
        )
        inference = inference_manifest().model_copy(
            update={
                "training_manifest_sha256": training_digest,
                "model_files_sha256": model_digest,
                "lemmas_sha256": "9" * 64,
            }
        )
        predictions = tuple(
            Prediction(
                "smoketest",
                index,
                notes[index].note_id,
                notes[index].subject_id,
                diagnosis,
                predicted=True,
                score=0.5,
            )
            for diagnosis in Diagnosis
        )
        folds.append(
            MeasuredFold(
                FixedInput(training, training_digest),
                FixedInput(inference),
                Mock(read=Mock(return_value=predictions)),
                FixedArtifact(digest=training.predictions_sha256),
                FixedArtifact(digest=model_digest),
                Mock(
                    measure=Mock(
                        return_value=FoldFeatures(
                            1,
                            tuple(
                                FeatureInfluence(
                                    d,
                                    f"synthetic-{number:02d}",
                                    (17 - number) / 100,
                                    0.2,
                                    1,
                                )
                                for d in Diagnosis
                                for number in range(1, 17)
                            ),
                        )
                    )
                ),
            )
        )
    evaluation = evaluation.model_copy(update={"folds": tuple(evaluated_folds)})
    corpus = NoteCorpus(
        Mock(read=Mock(return_value=notes)), None, evaluation.dataset_sha256, "9" * 64
    )
    return FeatureImportance(
        EvaluatedRow(
            FixedInput(evaluation, "e" * 64),
            Mock(read=Mock(return_value=METRIC_ROWS)),
            FixedArtifact(digest=evaluation.metrics_sha256),
        ),
        folds,
        Mock(load=Mock(return_value=corpus)),
        Mock(),
        FixedArtifact(digest="f" * 64),
        Mock(capture=Mock(return_value=evaluation.environment)),
        Mock(),
    )


def test_measures_only_held_out_texts() -> None:
    """Každý fold měří jen své odložené zprávy a zápis nese ověřené otisky."""
    step = importance_step()
    records = step.run()
    for index, fold in enumerate(step.folds, 1):
        cast("Mock", fold.features).measure.assert_called_once_with(
            (f"Synthetic text {index}.",), 1000
        )
    assert len(records) == 75
    for diagnosis in Diagnosis:
        assert {
            record.ranked.feature
            for record in records
            if record.ranked.diagnosis == diagnosis
        } == {f"synthetic-{number:02d}" for number in range(1, 16)}
    for record in records:
        assert (
            record.row_id,
            record.evaluation_manifest_sha256,
            record.metrics_sha256,
            record.dataset_sha256,
            record.split_sha256,
        ) == ("smoketest", "e" * 64, "c" * 64, "b" * 64, "c" * 64)
        assert (
            record.ranked.feature,
            record.ranked.notes,
            record.ranked.evaluated_notes,
        ) == (f"synthetic-{record.ranked.rank:02d}", 2, 2)
    cast("Mock", step.sink).write.assert_called_once_with(records)
    cast("Mock", step.manifest).write.assert_called_once_with(
        FeatureImportanceManifest(
            row_id="smoketest",
            top_features=15,
            candidate_features=1000,
            evaluation_manifest_sha256="e" * 64,
            dataset_sha256="b" * 64,
            split_sha256="c" * 64,
            lemmas_sha256="9" * 64,
            model_files_sha256=("3" * 64, "4" * 64),
            importance_sha256="f" * 64,
            environment=step.environment.capture(),
        )
    )


@pytest.mark.parametrize(
    ("corruption", "message"),
    [
        ("evaluation", "Evaluace foldu 1: training_manifest_sha256"),
        ("inference-training", "Manifest inference foldu 1: training_manifest_sha256"),
        ("model", "Manifest inference foldu 1: model_files_sha256"),
        ("predictions", "predictions_sha256"),
        ("cohort", "dataset_sha256"),
        ("fold-count", "Počet"),
    ],
)
def test_foreign_inputs_are_refused(corruption: str, message: str) -> None:
    """Cizí vstupy nic nezapíšou a chyba neobsahuje identifikátory zpráv."""
    step = importance_step()
    first, second = step.folds
    if corruption == "evaluation":
        second = replace(
            second, training=FixedInput(second.training.read().value, "0" * 64)
        )
    elif corruption == "inference-training":
        second = replace(
            second,
            inference=FixedInput(
                second.inference.read().value.model_copy(
                    update={"training_manifest_sha256": "0" * 64}
                )
            ),
        )
    elif corruption == "model":
        second = replace(second, model_file=FixedArtifact(digest="0" * 64))
    elif corruption == "predictions":
        first = replace(first, predictions_file=FixedArtifact(digest="0" * 64))
    elif corruption == "cohort":
        corpus = step.tables.load(strip_diagnostic_sections=False, lemmatized=False)
        step = replace(
            step,
            tables=Mock(
                load=Mock(return_value=replace(corpus, dataset_sha256="0" * 64))
            ),
        )
    step = replace(
        step, folds=(first,) if corruption == "fold-count" else (first, second)
    )
    with pytest.raises(InvalidInputError, match=message) as error:
        step.run()
    assert "note_id" not in str(error.value)
    assert "1-DS-1" not in str(error.value)
    cast("Mock", step.sink).write.assert_not_called()
    cast("Mock", step.manifest).write.assert_not_called()
    if corruption in {"evaluation", "inference-training", "model", "fold-count"}:
        cast("Mock", step.tables).load.assert_not_called()
