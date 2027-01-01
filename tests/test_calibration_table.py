"""Kalibrace oddělených foldů, ruční metriky a kontrakty pro R."""

from __future__ import annotations

from dataclasses import fields, replace
from math import log, sqrt
from typing import TYPE_CHECKING, cast
from unittest.mock import Mock

import pyarrow.parquet as pq
import pytest

from mediparse.application.calibration_table import CalibrationTable, ValidationFile
from mediparse.application.predicted_rows import PredictedRow, PredictionFile
from mediparse.application.run_table import EvaluatedRow
from mediparse.domain.calibration import (
    CalibrationBinRecord,
    CalibrationRecord,
    PlattScaling,
)
from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.evaluation import Prediction
from mediparse.domain.input_note import InputNote
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.language import Language
from mediparse.domain.validation_scoring import ValidationManifest
from mediparse.infrastructure.calibration_table import (
    CALIBRATION_BINS_SCHEMA,
    CALIBRATION_SCHEMA,
    ParquetCalibrationBinTable,
    ParquetCalibrationTable,
)
from tests.manifest_support import CONTRACTS, METRIC_ROWS, evaluation_manifest
from tests.support import FixedArtifact, FixedInput

if TYPE_CHECKING:
    from pathlib import Path


def calibration_step() -> CalibrationTable:
    """Složí dva foldy orákula T6 s odlišnou validací.

    Returns:
        Use case s paměťovými vstupy a zaznamenávajícím kalibrátorem.
    """
    evaluation = evaluation_manifest()
    notes, tests, validations = [], [], []
    for fold in evaluation.folds:
        test, validation = [], []
        for index, probability in enumerate((0.1, 0.1, 0.9, 0.9)):
            subject = 1 + index + fold.fold * 8
            truth = index >= (1 if fold.fold == 0 else 2)
            note = InputNote(
                f"{subject}-DS-1",
                subject,
                Language.EN,
                "Synthetic note.",
                frozenset(Diagnosis) if truth else frozenset(),
            )
            held = replace(note, subject_id=subject + 4, note_id=f"{subject + 4}-DS-1")
            notes.extend((note, held))
            for d in Diagnosis:
                test.append(
                    Prediction(
                        evaluation.row_id,
                        fold.fold,
                        note.note_id,
                        subject,
                        d,
                        truth,
                        log(probability / (1 - probability)),
                    )
                )
                validation.append(
                    Prediction(
                        evaluation.row_id,
                        fold.fold,
                        held.note_id,
                        held.subject_id,
                        d,
                        truth,
                        float(index + 10 + fold.fold * 10),
                    )
                )
        tests.append(
            PredictionFile(
                Mock(read=Mock(return_value=tuple(test))),
                FixedArtifact("predikce", fold.predictions_sha256),
            )
        )
        manifest = ValidationManifest(
            training_manifest_sha256=fold.training_manifest_sha256,
            model_files_sha256="e" * 64,
            dataset_sha256=evaluation.dataset_sha256,
            split_sha256=evaluation.split_sha256,
            lemmas_sha256=None,
            scores_sha256="f" * 64,
            validation_notes=4,
            environment=evaluation.environment,
        )
        validations.append(
            ValidationFile(
                FixedInput(manifest, str(fold.fold + 1) * 64),
                PredictionFile(
                    Mock(read=Mock(return_value=tuple(validation))),
                    FixedArtifact("validace", "f" * 64),
                ),
            )
        )
    row = PredictedRow(
        EvaluatedRow(
            FixedInput(evaluation, "a" * 64),
            Mock(read=Mock(return_value=METRIC_ROWS)),
            FixedArtifact("metriky", evaluation.metrics_sha256),
        ),
        tests,
    )
    return CalibrationTable(
        rows=(row,),
        validations=(validations,),
        notes=Mock(stream=Mock(side_effect=lambda: iter(notes))),
        cohort_file=FixedArtifact("kohorta", evaluation.dataset_sha256),
        calibrator=Mock(fit=Mock(return_value=PlattScaling(1, 0))),
        sink=Mock(),
        bins_sink=Mock(),
        calibration_file=FixedArtifact("souhrn", "c" * 64),
        bins_file=FixedArtifact("pásma", "d" * 64),
        environment=Mock(capture=Mock(return_value=evaluation.environment)),
        manifest=Mock(),
    )


def test_calibration_uses_only_validation_of_same_fold() -> None:
    """Ruční Brier 0,21/0,01 a ECE 0,25/0,1 dávají výběrové SD."""
    step = calibration_step()
    step.run()
    calls = cast("Mock", step.calibrator).fit.call_args_list
    assert [call.args for call in calls] == [
        (scores, truth)
        for _ in Diagnosis
        for scores, truth in (
            ([10.0, 11.0, 12.0, 13.0], [False, True, True, True]),
            ([20.0, 21.0, 22.0, 23.0], [False, False, True, True]),
        )
    ]
    records = cast("Mock", step.sink).write.call_args.args[0]
    for record in records:
        assert (
            record.brier_mean,
            record.brier_sd,
            record.ece_mean,
            record.ece_sd,
        ) == pytest.approx((0.11, 0.2 / sqrt(2), 0.175, 0.15 / sqrt(2)))
        assert record.evaluation_manifest_sha256 == "a" * 64
    bins = cast("Mock", step.bins_sink).write.call_args.args[0]
    for item, expected in zip(
        bins[:2], ((1, 4, 1, 0.1, 0.25), (13, 4, 4, 0.9, 1.0)), strict=True
    ):
        assert (item.bin, item.notes, item.positives) == expected[:3]
        assert (item.mean_probability, item.observed_share) == pytest.approx(
            expected[3:]
        )
    manifest = cast("Mock", step.manifest).write.call_args.args[0]
    assert manifest.bins == 15
    assert manifest.validation_manifests == {"smoketest": ("1" * 64, "2" * 64)}
    assert manifest.calibration_sha256 == "c" * 64
    assert manifest.bins_sha256 == "d" * 64


@pytest.mark.parametrize(
    "corruption", ["training", "scores", "missing-fold", "foreign-note"]
)
def test_foreign_calibration_inputs_are_refused(corruption: str) -> None:
    """Poškozené vstupy nezanechají žádný veřejný zápis."""
    step = calibration_step()
    first, second = step.validations[0]
    if corruption in {"training", "scores"}:
        loaded = first.manifest.read()
        field = (
            "training_manifest_sha256" if corruption == "training" else "scores_sha256"
        )
        first = replace(
            first,
            manifest=FixedInput(
                loaded.value.model_copy(update={field: "0" * 64}), loaded.sha256
            ),
        )
    elif corruption == "foreign-note":
        predictions = first.predictions.source.read()
        first = replace(
            first,
            predictions=replace(
                first.predictions,
                source=Mock(
                    read=Mock(
                        return_value=tuple(
                            replace(p, note_id="99-DS-1", subject_id=99)
                            for p in predictions
                        )
                    )
                ),
            ),
        )
    step = replace(
        step,
        validations=((first,) if corruption == "missing-fold" else (first, second),),
    )
    with pytest.raises(InvalidInputError) as error:
        step.run()
    assert "99-DS-1" not in str(error.value)
    cast("Mock", step.sink).write.assert_not_called()
    cast("Mock", step.bins_sink).write.assert_not_called()
    cast("Mock", step.manifest).write.assert_not_called()


CALIBRATION_FIXTURE_ROWS = tuple(
    CalibrationRecord(
        row,
        d,
        0.11,
        0.2 / sqrt(2),
        0.175,
        0.15 / sqrt(2),
        "a" * 64,
        "c" * 64,
        "b" * 64,
        "c" * 64,
    )
    for row in ("smoketest", "other")
    for d in Diagnosis
)
CALIBRATION_BIN_FIXTURE_ROWS = tuple(
    CalibrationBinRecord(
        row,
        d,
        index,
        4,
        positives,
        probability,
        observed,
        "a" * 64,
        "c" * 64,
        "b" * 64,
        "c" * 64,
    )
    for row in ("smoketest", "other")
    for d in Diagnosis
    for index, positives, probability, observed in (
        (1, 1, 0.1, 0.25),
        (13, 4, 0.9, 1.0),
    )
)


@pytest.mark.parametrize("name", ["calibration", "calibration_bins"])
def test_calibration_fixtures_match_writer(tmp_path: Path, name: str) -> None:
    """Konzumentské fixture vznikly zapisovačem a mají přísné schéma."""
    output = tmp_path / f"{name}.parquet"
    if name == "calibration":
        ParquetCalibrationTable(output).write(CALIBRATION_FIXTURE_ROWS)
        schema, record_type = CALIBRATION_SCHEMA, CalibrationRecord
    else:
        ParquetCalibrationBinTable(output).write(CALIBRATION_BIN_FIXTURE_ROWS)
        schema, record_type = CALIBRATION_BINS_SCHEMA, CalibrationBinRecord
    assert output.read_bytes() == (CONTRACTS / output.name).read_bytes()
    assert pq.read_schema(output) == schema
    assert [field.name for field in fields(record_type)] == schema.names
    assert all(not field.nullable for field in schema)
