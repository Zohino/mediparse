"""Validační pacienti podle skutečného tréninku a odmítnutí cizí provenance."""

from dataclasses import replace
from pathlib import Path
from typing import cast
from unittest.mock import Mock

import pytest

from mediparse.application.validation_scoring import ValidationScoring
from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.evaluation import Prediction, classify_scores
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.scoring_model import ScorePrecision
from mediparse.domain.split import SharedSplit, Split, SplitConfig
from mediparse.domain.validation_scoring import ensure_validation_thresholds
from mediparse.entrypoints.validation_scoring import ValidationScoringPaths
from mediparse.infrastructure.sklearn_split import StratifiedGroupFolds
from tests.manifest_support import inference_manifest, training_manifest
from tests.model_support import parsed_training_config
from tests.support import FixedArtifact, FixedInput
from tests.training_validation_support import NOTES, SCORES, training_step

VALIDATION_NOTES = tuple(
    replace(
        NOTES[(subject - 1) % len(NOTES)],
        note_id=f"{subject}-DS-1",
        subject_id=subject,
        text=f"syntetický text {subject}",
    )
    for subject in range(1, 49)
)
VALIDATION_SPLIT = SharedSplit(
    SplitConfig(seed=0, folds=2),
    Split((frozenset(range(1, 25)), frozenset(range(25, 49))), frozenset()),
)


def validation_step() -> tuple[ValidationScoring, Mock]:
    """Spustí trénink a vytvoří skórování nad stejným modelem a vstupy.

    Returns:
        Skórování a trenér zachycující skutečné validační texty.
    """
    training, trainer, store, _ = training_step(VALIDATION_NOTES, VALIDATION_SPLIT)
    training = replace(training, partitioner=StratifiedGroupFolds())
    config = parsed_training_config(
        row_id="validation-row", validation_parts=2, seed=1, fold=1
    )
    report = training.run(config)
    manifest = training_manifest(split_sha256=report.split_sha256).model_copy(
        update={
            "row_id": config.row_id,
            "seed": config.seed,
            "fold": config.fold,
            "input": config.input.model_copy(update={"lemmatized": True}),
            "lemmas_sha256": "9" * 64,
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
                    lemmas_sha256=manifest.lemmas_sha256,
                    strip=None,
                    table=Mock(read=Mock(return_value=VALIDATION_NOTES)),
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
    training = step.training.read()
    validation_notes = [note for note in VALIDATION_NOTES if note.text in validation]
    expected = [
        Prediction(
            training.value.row_id,
            1,
            note.note_id,
            note.subject_id,
            diagnosis,
            SCORES[diagnosis][index % 4] >= training.value.thresholds[diagnosis],
            SCORES[diagnosis][index % 4],
        )
        for index, note in enumerate(validation_notes)
        for diagnosis in Diagnosis
    ]
    assert predictions == expected
    assert {p.subject_id for p in predictions}.isdisjoint(
        VALIDATION_SPLIT.split.folds[1]
    )
    assert {n.subject_id for n in VALIDATION_NOTES if n.text in fit}.isdisjoint(
        p.subject_id for p in predictions
    )
    manifest = cast("Mock", step.manifest).write.call_args.args[0]
    assert manifest.training_manifest_sha256 == training.sha256
    assert manifest.model_files_sha256 == "e" * 64
    assert manifest.scores_sha256 == "f" * 64
    assert manifest.validation_notes == len(validation)
    assert manifest.lemmas_sha256 == "9" * 64
    assert manifest.environment == training.value.environment
    assert manifest.dataset_sha256 == training.value.dataset_sha256
    assert manifest.split_sha256 == VALIDATION_SPLIT.split.sha256()
    cast("Mock", step.environment).prepare.assert_called_once_with(training.value)


@pytest.mark.parametrize(
    ("corruption", "message"),
    [
        ("model", "model_files_sha256"),
        ("split", "Split neodpovídá tréninku: split_sha256"),
        ("cohort", "dataset_sha256"),
        ("threshold", "Prah tréninku"),
        ("inference-training", "training_manifest_sha256"),
    ],
)
def test_foreign_validation_inputs_are_refused(corruption: str, message: str) -> None:
    """Chyba nezapíše skóre ani manifest a hláška nenese identifikátory."""
    step, _ = validation_step()
    if corruption == "model":
        step = replace(step, model_file=FixedArtifact("model", "0" * 64))
    elif corruption == "split":
        shared = replace(
            VALIDATION_SPLIT,
            split=replace(
                VALIDATION_SPLIT.split,
                folds=tuple(reversed(VALIDATION_SPLIT.split.folds)),
            ),
        )
        step = replace(step, split=Mock(read=Mock(return_value=shared)))
    elif corruption == "cohort":
        corpus = step.tables.load(strip_diagnostic_sections=False, lemmatized=False)
        cast("Mock", corpus).dataset_sha256 = "0" * 64
    elif corruption == "inference-training":
        original = step.inference.read()
        step = replace(
            step,
            inference=FixedInput(
                original.value.model_copy(
                    update={"training_manifest_sha256": "0" * 64}
                ),
                original.sha256,
            ),
        )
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
    with pytest.raises(InvalidInputError, match=message) as error:
        step.run()
    assert "note_id" not in str(error.value)
    assert "subject_id" not in str(error.value)
    assert not any(n.note_id in str(error.value) for n in VALIDATION_NOTES)
    cast("Mock", step.scores).write.assert_not_called()
    cast("Mock", step.manifest).write.assert_not_called()


@pytest.mark.parametrize(("difference", "accepted"), [(4e-4, True), (6e-4, False)])
def test_single_precision_threshold_tolerance(
    difference: float, *, accepted: bool
) -> None:
    """Rozdíl pod 5e-4 projde, rozdíl nad 5e-4 poruší soulad prahu."""
    scores = dict.fromkeys(Diagnosis, (1.0 + difference,))
    thresholds = dict.fromkeys(Diagnosis, 1.0)
    if accepted:
        ensure_validation_thresholds(scores, thresholds, ScorePrecision.SINGLE)
    else:
        with pytest.raises(InvalidInputError, match="Prah tréninku"):
            ensure_validation_thresholds(scores, thresholds, ScorePrecision.SINGLE)


def test_paths_ignore_czech_provenance_inputs() -> None:
    """Cesty skórování přijmou další závislosti DAG pro českou provenanci."""
    names = (
        "cohort",
        "lemmas",
        "split",
        "model",
        "predictions",
        "training_manifest",
        "inference_manifest",
        "lexicon",
    )
    inputs = {name: f"D/{name}" for name in names} | {
        "translation": "R/translation.json",
        "lemmatization": "R/lemmatization.json",
    }
    outputs = {"scores": "D/scores", "manifest": "R/manifest"}
    paths = ValidationScoringPaths.of(inputs, outputs)
    assert vars(paths) == {
        name: Path(value)
        for name, value in (inputs | outputs).items()
        if name not in {"translation", "lemmatization"}
    }
