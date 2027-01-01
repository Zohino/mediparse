"""Vstupní bod kroku evaluate_model: metriky z predikcí a odmítnutí vstupu."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Final

import pyarrow.parquet as pq
import pytest

from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.language import Language
from mediparse.domain.matrix import Ablation
from mediparse.domain.run_manifest import EvaluationManifest
from mediparse.entrypoints import model_evaluation, model_inference, model_training
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.infrastructure.json_file import write_model
from mediparse.infrastructure.note_table import ParquetNoteTable
from mediparse.infrastructure.prediction_table import ParquetPredictionTable
from mediparse.infrastructure.split_table import ParquetSplitTable
from mediparse.infrastructure.windows_energy import WindowsPackageEnergy
from tests.manifest_support import training_manifest
from tests.model_support import (
    diagnosis_notes,
    prediction,
    separable_notes,
    write_split,
)
from tests.support import (
    REPOSITORY_MEASUREMENT_PROTOCOL,
    REVISION,
    fixed_revision,
    logged,
    missing_revision,
)
from tests.training_support import training_inputs

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from mediparse.domain.evaluation import Prediction
    from mediparse.domain.split import SharedSplit

PATIENTS: Final = 24


@dataclass(frozen=True)
class _Inputs:
    predictions: tuple[Path, ...]
    notes: Path
    split: Path
    metrics: Path
    training_manifests: tuple[Path, ...]
    manifest: Path
    test_predictions: tuple[Prediction, ...]

    @property
    def paths(self) -> model_evaluation.EvaluationPaths:
        return model_evaluation.EvaluationPaths(
            predictions=self.predictions,
            cohort=self.notes,
            split=self.split,
            metrics=self.metrics,
            training_manifests=self.training_manifests,
            manifest=self.manifest,
        )

    def run(self) -> ExitCode:
        return model_evaluation.run(
            paths=self.paths, environ={}, revision=fixed_revision
        )


def _inputs(root: Path, shared: SharedSplit | None = None) -> _Inputs:
    corpus = separable_notes(PATIENTS)
    notes = root / "notes.parquet"
    ParquetNoteTable(notes).write(corpus)
    split = root / "splits.parquet"
    if shared is None:
        shared = write_split(split, corpus)
    else:
        ParquetSplitTable(split).write(shared)
    items = tuple(
        prediction(
            note.note_id,
            fold=fold,
            score=1.0 if Diagnosis.DIABETES in note.labels else -1.0,
        )
        for fold in range(2)
        for note in shared.split.holdout(corpus, fold).test
    )
    predictions = tuple(root / f"predictions-{fold}.parquet" for fold in range(2))
    for fold, path in enumerate(predictions):
        ParquetPredictionTable(path).write([p for p in items if p.fold == fold])
    inputs = _Inputs(
        predictions,
        notes,
        split,
        root / "build" / "metrics.parquet",
        tuple(root / f"run_manifest-{k}.json" for k in range(2)),
        root / "build" / "evaluation_manifest.json",
        items,
    )
    _record_training(inputs)
    return inputs


def _record_training(inputs: _Inputs) -> None:
    for fold, (manifest, predictions) in enumerate(
        zip(inputs.training_manifests, inputs.predictions, strict=True)
    ):
        write_model(
            manifest,
            training_manifest(
                predictions_sha256=hashlib.sha256(predictions.read_bytes()).hexdigest(),
                dataset_sha256=hashlib.sha256(inputs.notes.read_bytes()).hexdigest(),
                split_sha256=ParquetSplitTable(inputs.split).read().split.sha256(),
            ).model_copy(update={"fold": fold}),
        )


def _rewrite_predictions(inputs: _Inputs, items: Sequence[Prediction]) -> None:
    for fold, path in enumerate(inputs.predictions):
        ParquetPredictionTable(path).write([p for p in items if p.fold == fold])
    _record_training(inputs)


def test_writes_metrics_row(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Predikce obou foldů dají metrics.parquet s jedním řádkem a hodnotami v [0, 1]."""
    caplog.set_level(logging.INFO, logger="mediparse.application.model_evaluation_run")
    inputs = _inputs(tmp_path)

    code = inputs.run()

    assert code is ExitCode.OK
    rows = pq.read_table(inputs.metrics).to_pylist()
    assert rows[0]["test_positives"] >= 10
    assert rows[0]["test_notes"] - rows[0]["test_positives"] >= 10
    assert logged(caplog, "mediparse.application.model_evaluation_run") == [
        f"Řádek row, diagnóza diabetes: F1 1.000, ROC-AUC 1.000 ± 0.000, PR-AUC 1.000 ± 0.000 na {len(inputs.test_predictions)} zprávách."
    ]
    assert len(rows) == 1
    assert (rows[0]["row_id"], rows[0]["diagnosis"]) == ("row", "diabetes")
    assert rows[0]["test_notes"] == len(inputs.test_predictions)
    for name in (
        "precision",
        "recall",
        "f1",
        "accuracy",
        "roc_auc_mean",
        "roc_auc_sd",
        "pr_auc_mean",
        "pr_auc_sd",
    ):
        assert 0.0 <= rows[0][name] <= 1.0


def test_incomplete_predictions_are_refused_with_count_only(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Predikce bez jedné testovací zprávy foldu krok odmítne, log nese počet bez note_id."""
    inputs = _inputs(tmp_path)
    _rewrite_predictions(inputs, inputs.test_predictions[1:])

    code = inputs.run()

    assert code is ExitCode.REFUSED
    assert not inputs.metrics.exists()
    assert "chybí 1, navíc 0" in caplog.text
    assert "-DS-" not in caplog.text


def test_prediction_of_note_outside_test_is_refused(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Predikce zprávy, která do testu foldu nepatří, krok odmítne."""
    inputs = _inputs(tmp_path)
    foreign = prediction("999-DS-1", score=1.0, fold=0)
    assert foreign.note_id not in {item.note_id for item in inputs.test_predictions}
    _rewrite_predictions(inputs, (*inputs.test_predictions, foreign))

    code = inputs.run()

    assert code is ExitCode.REFUSED
    assert not inputs.metrics.exists()
    assert "navíc 1" in caplog.text


def test_missing_input_is_refused(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Chybějící predikce, zprávy nebo split krok odmítne a log jmenuje soubor."""
    for name in ("predictions", "cohort", "split"):
        root = tmp_path / name
        root.mkdir()
        inputs = _inputs(root)
        missing = root / "none.parquet"
        code = model_evaluation.run(
            environ={},
            paths=replace(
                inputs.paths,
                **{
                    name: (inputs.predictions[0], missing)
                    if name == "predictions"
                    else missing
                },
            ),
            revision=fixed_revision,
        )

        assert code is ExitCode.REFUSED
        assert not inputs.metrics.exists()
    assert caplog.text.count("none.parquet") == len(("predictions", "cohort", "split"))


def test_single_class_is_refused(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Jediná třída pravdy krok odmítne bez tracebacku a nic nevznikne."""
    inputs = _inputs(tmp_path)
    table = ParquetNoteTable(inputs.notes)
    test_ids = {item.note_id for item in inputs.test_predictions}
    table.write([
        replace(note, labels=note.labels | {Diagnosis.DIABETES})
        if note.note_id in test_ids
        else note
        for note in table.read()
    ])

    _record_training(inputs)
    code = inputs.run()

    assert code is ExitCode.REFUSED
    assert not inputs.metrics.exists()
    assert "diabetes" in caplog.text
    assert "aspoň 10" in caplog.text
    assert "Traceback" not in caplog.text


def test_all_negative_predictions_are_evaluated_against_labels(tmp_path: Path) -> None:
    """Samé záporné predikce mají F1 a recall nula a při stejných skóre ROC-AUC půl."""
    inputs = _inputs(tmp_path)
    _rewrite_predictions(
        inputs,
        [
            replace(item, predicted=False, score=-1.0)
            for item in inputs.test_predictions
        ],
    )

    code = inputs.run()

    assert code is ExitCode.OK
    (row,) = pq.read_table(inputs.metrics).to_pylist()
    assert row["f1"] == pytest.approx(0.0)
    assert row["recall"] == pytest.approx(0.0)
    assert row["roc_auc_mean"] == pytest.approx(0.5)


def test_evaluation_manifest_records_digests_and_is_deterministic(
    tmp_path: Path,
) -> None:
    """A6: manifest váže bajty metrik a všech vstupů a opakování ho nezmění."""
    inputs = _inputs(tmp_path)
    assert inputs.run() is ExitCode.OK
    first = inputs.manifest.read_bytes()
    manifest = EvaluationManifest.model_validate_json(first)

    for field, path in (
        ("metrics_sha256", inputs.metrics),
        ("dataset_sha256", inputs.notes),
    ):
        assert getattr(manifest, field) == hashlib.sha256(path.read_bytes()).hexdigest()
    for fold, training, predictions in zip(
        manifest.folds, inputs.training_manifests, inputs.predictions, strict=True
    ):
        assert (
            fold.training_manifest_sha256
            == hashlib.sha256(training.read_bytes()).hexdigest()
        )
        assert (
            fold.predictions_sha256
            == hashlib.sha256(predictions.read_bytes()).hexdigest()
        )
    assert (
        manifest.split_sha256 == ParquetSplitTable(inputs.split).read().split.sha256()
    )
    assert manifest.row_id == "row"
    assert manifest.environment.source == REVISION
    assert tuple(manifest.environment.packages) == model_evaluation.PACKAGES
    assert inputs.run() is ExitCode.OK
    assert inputs.manifest.read_bytes() == first


@pytest.mark.parametrize("input_name", ["cohort", "split"])
def test_changed_model_input_table_is_refused(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, input_name: str
) -> None:
    """A5: jiné bajty kohorty se stejnými klíči i jiné přiřazení splitu se odmítnou."""
    inputs = _inputs(tmp_path)
    table = ParquetNoteTable(inputs.notes)
    if input_name == "cohort":
        notes = table.read()
        table.write([replace(notes[0], text=notes[0].text + " synthetic"), *notes[1:]])
        field = "dataset_sha256"
    else:
        shared = ParquetSplitTable(inputs.split).read()
        ParquetSplitTable(inputs.split).write(
            replace(
                shared,
                split=replace(shared.split, folds=tuple(reversed(shared.split.folds))),
            )
        )
        field = "split_sha256"

    assert inputs.run() is ExitCode.REFUSED
    assert field in caplog.text
    assert str(inputs.training_manifests[0]) in caplog.text
    assert not inputs.metrics.exists()
    assert not inputs.manifest.exists()


@pytest.mark.parametrize("content", [None, "{}", "neplatný JSON"])
def test_missing_or_invalid_training_manifest_is_refused(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, content: str | None
) -> None:
    """Chybějící nebo neplatný manifest skončí REFUSED před zápisem výstupů."""
    inputs = _inputs(tmp_path)
    inputs.training_manifests[0].unlink()
    if content is not None:
        inputs.training_manifests[0].write_text(content, encoding="utf-8")

    assert inputs.run() is ExitCode.REFUSED
    assert str(inputs.training_manifests[0]) in caplog.text
    assert not inputs.metrics.exists()
    assert not inputs.manifest.exists()


def test_unreadable_revision_is_refused_before_evaluation(tmp_path: Path) -> None:
    """Nečitelná revize odmítne evaluaci před prvním výstupem."""
    inputs = _inputs(tmp_path)
    code = model_evaluation.run(
        paths=inputs.paths,
        environ={},
        revision=missing_revision,
    )
    assert code is ExitCode.REFUSED
    assert not inputs.metrics.exists()
    assert not inputs.manifest.exists()


def test_evaluates_lemmatized_training(tmp_path: Path) -> None:
    """Evaluace lemmatizovaného modelu dál ověřuje původní kohortu."""
    notes = diagnosis_notes(separable_notes(48))
    cohort = tmp_path / "cohort.parquet"
    ParquetNoteTable(cohort).write(notes)
    split = tmp_path / "splits.parquet"
    write_split(split, notes)
    paths = training_inputs(tmp_path, notes, ablation=Ablation.LEMMATIZED)
    ParquetNoteTable(paths.corpus.lemmas).write(
        replace(note, text=note.text.upper()) for note in notes
    )
    predictions, manifests = [], []
    for fold in range(2):
        current = replace(
            paths,
            predictions=tmp_path / f"pred-{fold}.parquet",
            manifest=tmp_path / f"train-{fold}.json",
        )
        assert (
            model_training.run(
                paths=current,
                row_id="row",
                fold=fold,
                environ={},
                revision=fixed_revision,
                cuda_visible_devices="",
                cuda_device_order=None,
            )
            is ExitCode.OK
        )
        predictions.append(current.predictions)
        manifests.append(current.manifest)
    assert (
        model_evaluation.run(
            paths=model_evaluation.EvaluationPaths(
                predictions=tuple(predictions),
                cohort=paths.corpus.cohort,
                split=paths.corpus.split,
                metrics=tmp_path / "metrics.parquet",
                training_manifests=tuple(manifests),
                manifest=tmp_path / "evaluation.json",
            ),
            environ={},
            revision=fixed_revision,
        )
        is ExitCode.OK
    )


def test_czech_row_is_evaluated_and_inferred(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Česká evaluace a inference zachovají kohortu a odmítnou anglickou náhradu."""
    paths = training_inputs(
        tmp_path, diagnosis_notes(separable_notes(48)), language=Language.CS
    )
    predictions, manifests = [], []
    for fold in range(2):
        current = replace(
            paths,
            model=tmp_path / f"model-{fold}",
            predictions=tmp_path / f"pred-{fold}.parquet",
            manifest=tmp_path / f"train-{fold}.json",
        )
        assert (
            model_training.run(
                paths=current,
                row_id="row",
                fold=fold,
                environ={},
                revision=fixed_revision,
                cuda_visible_devices="",
                cuda_device_order=None,
            )
            is ExitCode.OK
        )
        predictions.append(current.predictions)
        manifests.append(current.manifest)
    evaluation = model_evaluation.EvaluationPaths(
        predictions=tuple(predictions),
        cohort=paths.corpus.cohort,
        split=paths.corpus.split,
        metrics=tmp_path / "metrics.parquet",
        training_manifests=tuple(manifests),
        manifest=tmp_path / "evaluation.json",
    )
    assert (
        model_evaluation.run(paths=evaluation, environ={}, revision=fixed_revision)
        is ExitCode.OK
    )
    assert (
        EvaluationManifest.model_validate_json(
            evaluation.manifest.read_bytes()
        ).dataset_sha256
        == hashlib.sha256(paths.corpus.cohort.read_bytes()).hexdigest()
    )
    inference = model_inference.InferencePaths(
        cohort=paths.corpus.cohort,
        lemmas=paths.corpus.lemmas,
        training_manifest=manifests[0],
        protocol=REPOSITORY_MEASUREMENT_PROTOCOL,
        manifest=tmp_path / "inference_manifest.json",
        lexicon=paths.corpus.lexicon,
        model=tmp_path / "model-0",
        predictions=predictions[0],
        inference=tmp_path / "inference.parquet",
        costs=tmp_path / "inference_costs.json",
    )

    def infer(inputs: model_inference.InferencePaths) -> ExitCode:
        return model_inference.run(
            revision=fixed_revision,
            threads=2,
            device="cpu",
            paths=inputs,
            package_energy=WindowsPackageEnergy(powershell=tmp_path / "missing"),
            environ={},
            cuda_visible_devices="",
            cuda_device_order=None,
        )

    assert infer(inference) is ExitCode.OK
    assert (
        ParquetPredictionTable(inference.inference).read()
        == ParquetPredictionTable(predictions[0]).read()
    )
    english = tmp_path / "en.parquet"
    ParquetNoteTable(english).write(
        replace(note, language=Language.EN)
        for note in ParquetNoteTable(paths.corpus.cohort).read()
    )
    assert (
        model_evaluation.run(
            paths=replace(evaluation, cohort=english),
            environ={},
            revision=fixed_revision,
        )
        is ExitCode.REFUSED
    )
    assert "dataset_sha256" in caplog.text
    caplog.clear()
    assert infer(replace(inference, cohort=english)) is ExitCode.REFUSED
    assert "dataset_sha256" in caplog.text
