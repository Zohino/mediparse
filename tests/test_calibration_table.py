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
    CalibrationMethod,
    CalibrationPlan,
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


CALIBRATION_TRUTH = {
    Diagnosis.DIABETES: ((False, True, True, True), (False, False, True, True)),
    Diagnosis.COPD: ((True, False, False, False),) * 2,
    Diagnosis.CKD: ((False, True, False, False), (True, False, True, False)),
    Diagnosis.PNEUMONIA: ((True, True, True, False),) * 2,
    Diagnosis.ATRIAL_FIBRILLATION: ((False, True, False, True),) * 2,
}
CALIBRATION_PROBABILITIES = {
    Diagnosis.DIABETES: (0.1, 0.1, 0.9, 0.9),
    Diagnosis.COPD: (0.2,) * 4,
    Diagnosis.CKD: (0.4,) * 4,
    Diagnosis.PNEUMONIA: (0.6,) * 4,
    Diagnosis.ATRIAL_FIBRILLATION: (0.8,) * 4,
}


def calibration_step() -> CalibrationTable:
    """Složí dva foldy orákula T6 s odlišnou validací.

    Returns:
        Use case s paměťovými vstupy a zaznamenávajícím kalibrátorem.
    """
    evaluation = evaluation_manifest().model_copy(update={"split_sha256": "d" * 64})
    notes, tests, validations = [], [], []
    for fold in evaluation.folds:
        test, validation = [], []
        for index in range(4):
            subject = 1 + index + fold.fold * 8
            note = InputNote(
                f"{subject}-DS-1",
                subject,
                Language.EN,
                "Synthetic note.",
                frozenset(
                    d for d in Diagnosis if CALIBRATION_TRUTH[d][fold.fold][index]
                ),
            )
            held = replace(note, subject_id=subject + 4, note_id=f"{subject + 4}-DS-1")
            notes.extend((note, held))
            for diagnosis_index, d in enumerate(Diagnosis):
                truth = CALIBRATION_TRUTH[d][fold.fold][index]
                probability = CALIBRATION_PROBABILITIES[d][index]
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
                        float(index + 10 + fold.fold * 10 + diagnosis_index * 100),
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
        calibrators={
            CalibrationMethod.PLATT: Mock(fit=Mock(return_value=PlattScaling(1, 0))),
            CalibrationMethod.ISOTONIC: Mock(
                fit=Mock(
                    side_effect=lambda _scores, truth: Mock(
                        probabilities=lambda scores: (
                            [sum(truth) / len(truth)] * len(scores)
                        )
                    )
                )
            ),
        },
        plan=FixedInput(CalibrationPlan(parts=2, seed=7), "9" * 64),
        partitioner=Mock(
            partition=Mock(
                side_effect=lambda subjects, _truth, _parts, _seed: (
                    frozenset(subjects[:2]),
                    frozenset(subjects[2:]),
                )
            )
        ),
        sink=Mock(),
        bins_sink=Mock(),
        calibration_file=FixedArtifact("souhrn", "c" * 64),
        bins_file=FixedArtifact("pásma", "d" * 64),
        environment=Mock(capture=Mock(return_value=evaluation.environment)),
        manifest=Mock(),
    )


def test_calibration_uses_only_validation_of_same_fold() -> None:
    """Diabetes zachová T6, další diagnózy mají jiné pravdy i skóre.

    Pro konstantní p platí Brier = (k(1-p)^2 + (4-k)p^2)/4 a ECE = |k/4-p|.
    CKD má k=1 a k=2, tedy Brier 0,21 a 0,26; ostatní mají shodné foldy.
    """
    step = calibration_step()
    step.run()
    calls = cast("Mock", step.calibrators[CalibrationMethod.PLATT]).fit.call_args_list
    assert [call.args for call in calls if len(call.args[0]) == 4] == [
        ([10.0, 11.0, 12.0, 13.0], [False, True, True, True]),
        ([20.0, 21.0, 22.0, 23.0], [False, False, True, True]),
        ([110.0, 111.0, 112.0, 113.0], [True, False, False, False]),
        ([120.0, 121.0, 122.0, 123.0], [True, False, False, False]),
        ([210.0, 211.0, 212.0, 213.0], [False, True, False, False]),
        ([220.0, 221.0, 222.0, 223.0], [True, False, True, False]),
        ([310.0, 311.0, 312.0, 313.0], [True, True, True, False]),
        ([320.0, 321.0, 322.0, 323.0], [True, True, True, False]),
        ([410.0, 411.0, 412.0, 413.0], [False, True, False, True]),
        ([420.0, 421.0, 422.0, 423.0], [False, True, False, True]),
    ]
    all_records = cast("Mock", step.sink).write.call_args.args[0]
    records = [r for r in all_records if r.method is CalibrationMethod.PLATT]
    assert [(r.row_id, r.diagnosis) for r in records] == [
        ("smoketest", d) for d in Diagnosis
    ]
    for record, expected in zip(
        records,
        (
            (0.11, 0.2 / sqrt(2), 0.175, 0.15 / sqrt(2)),
            (0.19, 0, 0.05, 0),
            ((0.21 + 0.26) / 2, 0.05 / sqrt(2), 0.125, 0.05 / sqrt(2)),
            (0.21, 0, 0.15, 0),
            (0.34, 0, 0.3, 0),
        ),
        strict=True,
    ):
        assert (
            record.brier_mean,
            record.brier_sd,
            record.ece_mean,
            record.ece_sd,
        ) == pytest.approx(expected)
    all_bins = cast("Mock", step.bins_sink).write.call_args.args[0]
    bins = [b for b in all_bins if b.method is CalibrationMethod.PLATT]
    assert [(b.row_id, b.diagnosis) for b in bins] == [
        ("smoketest", d)
        for d in (
            Diagnosis.DIABETES,
            Diagnosis.DIABETES,
            Diagnosis.COPD,
            Diagnosis.CKD,
            Diagnosis.PNEUMONIA,
            Diagnosis.ATRIAL_FIBRILLATION,
        )
    ]
    for item, expected in zip(
        bins,
        (
            (1, 4, 1, 0.1, 0.25),
            (13, 4, 4, 0.9, 1.0),
            (2, 8, 2, 0.2, 0.25),
            (5, 8, 3, 0.4, 0.375),
            (8, 8, 6, 0.6, 0.75),
            (11, 8, 4, 0.8, 0.5),
        ),
        strict=True,
    ):
        assert (item.bin, item.notes, item.positives) == expected[:3]
        assert (item.mean_probability, item.observed_share) == pytest.approx(
            expected[3:]
        )
    for record in (*records, *bins):
        assert (
            record.evaluation_manifest_sha256,
            record.metrics_sha256,
            record.dataset_sha256,
            record.split_sha256,
        ) == ("a" * 64, "c" * 64, "b" * 64, "d" * 64)
    manifest = cast("Mock", step.manifest).write.call_args.args[0]
    assert manifest.bins == 15
    assert manifest.validation_manifests == {"smoketest": ("1" * 64, "2" * 64)}
    assert manifest.calibration_sha256 == "c" * 64
    assert manifest.bins_sha256 == "d" * 64


def test_primary_method_and_isotonic_rows_come_from_validation() -> None:
    """Hlavní převod a jeho metriky vycházejí z oddělené validace pacientů."""
    step = calibration_step()
    step.run()
    calls = cast("Mock", step.calibrators[CalibrationMethod.PLATT]).fit.call_args_list
    all_records = cast("Mock", step.sink).write.call_args.args[0]
    records = [r for r in all_records if r.method is CalibrationMethod.PLATT]
    all_bins = cast("Mock", step.bins_sink).write.call_args.args[0]
    manifest = cast("Mock", step.manifest).write.call_args.args[0]
    assert [call.args for call in calls if len(call.args[0]) == 2][:2] == [
        ([12, 13], [True, True]),
        ([10, 11], [False, True]),
    ]
    assert [(r.diagnosis, r.method) for r in all_records] == [
        (d, method) for d in Diagnosis for method in CalibrationMethod
    ]
    isotonic = [r for r in all_records if r.method is CalibrationMethod.ISOTONIC]
    assert [r.brier_mean for r in isotonic] == pytest.approx([
        0.21875,
        0.1875,
        0.21875,
        0.1875,
        0.25,
    ])
    assert [r.ece_mean for r in isotonic] == [0] * 5
    assert [r.validation_brier_mean for r in isotonic] == pytest.approx([
        0.6875,
        0.375,
        0.3125,
        0.375,
        0.25,
    ])
    assert [r.validation_brier_mean for r in records] == pytest.approx(
        [0.375, 0.75, 0.625, 0.25, 0.5], abs=1e-4
    )
    isotonic_bins = [b for b in all_bins if b.method is CalibrationMethod.ISOTONIC]
    assert [
        (b.bin, b.notes, b.positives, b.mean_probability, b.observed_share)
        for b in isotonic_bins
    ] == [
        (7, 4, 2, 0.5, 0.5),
        (11, 4, 3, 0.75, 0.75),
        (3, 8, 2, 0.25, 0.25),
        (3, 4, 1, 0.25, 0.25),
        (7, 4, 2, 0.5, 0.5),
        (11, 8, 6, 0.75, 0.75),
        (7, 8, 4, 0.5, 0.5),
    ]
    assert manifest.validation_brier[CalibrationMethod.PLATT] == pytest.approx(
        (0.5, 0.5), abs=1e-4
    )
    assert manifest.validation_brier[CalibrationMethod.ISOTONIC] == pytest.approx((
        0.35,
        0.45,
    ))
    assert manifest.primary_method is CalibrationMethod.ISOTONIC
    assert manifest.plan_sha256 == "9" * 64
    assert [
        call.args for call in cast("Mock", step.partitioner).partition.call_args_list
    ] == [
        (
            list(range(5 + fold * 8, 9 + fold * 8)),
            [int(t) for t in CALIBRATION_TRUTH[d][fold]],
            2,
            7,
        )
        for d in Diagnosis
        for fold in range(2)
    ]


def test_fewer_validation_patients_than_parts_is_refused() -> None:
    """Dělení validace odmítne příliš mnoho částí doménovou chybou."""
    step = replace(
        calibration_step(), plan=FixedInput(CalibrationPlan(parts=5, seed=7), "9" * 64)
    )
    with pytest.raises(
        InvalidInputError,
        match=r"^Pacientů je 4, dělení do 5 částí potřebuje aspoň 5\.$",
    ):
        step.run()


@pytest.mark.parametrize(
    ("corruption", "message"),
    [
        ("training", "training_manifest_sha256"),
        ("scores", "scores_sha256"),
        ("missing-fold", "Počet validačních souborů neodpovídá počtu foldů evaluace"),
        ("foreign-note", "Počet predikcí bez zprávy v kohortě: 20"),
        ("missing-row", "Počet řádků validace neodpovídá evaluaci"),
        ("foreign-test-note", "Počet predikcí bez zprávy v kohortě: 20"),
    ],
)
def test_foreign_calibration_inputs_are_refused(corruption: str, message: str) -> None:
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
    elif corruption in {"foreign-note", "foreign-test-note"}:
        row = step.rows[0]
        file = first.predictions if corruption == "foreign-note" else row.predictions[0]
        changed = replace(
            file,
            source=Mock(
                read=Mock(
                    return_value=tuple(
                        replace(p, note_id="99-DS-1", subject_id=99)
                        for p in file.source.read()
                    )
                )
            ),
        )
        if corruption == "foreign-note":
            first = replace(first, predictions=changed)
        else:
            step = replace(
                step, rows=(replace(row, predictions=(changed, *row.predictions[1:])),)
            )
    step = replace(
        step,
        validations=()
        if corruption == "missing-row"
        else ((first,) if corruption == "missing-fold" else (first, second),),
    )
    with pytest.raises(InvalidInputError, match=message) as error:
        step.run()
    assert "99-DS-1" not in str(error.value)
    cast("Mock", step.sink).write.assert_not_called()
    cast("Mock", step.bins_sink).write.assert_not_called()
    cast("Mock", step.manifest).write.assert_not_called()


CALIBRATION_FIXTURE_ROWS = tuple(
    CalibrationRecord(
        row,
        d,
        method,
        0.11 if method is CalibrationMethod.PLATT else 0.09,
        0.2 / sqrt(2) if method is CalibrationMethod.PLATT else 0.01,
        0.175 if method is CalibrationMethod.PLATT else 0.05,
        0.15 / sqrt(2) if method is CalibrationMethod.PLATT else 0.02,
        0.12 if method is CalibrationMethod.PLATT else 0.10,
        "a" * 64,
        "c" * 64,
        "b" * 64,
        "c" * 64,
    )
    for row in ("smoketest", "other")
    for d in Diagnosis
    for method in CalibrationMethod
)
CALIBRATION_BIN_FIXTURE_ROWS = tuple(
    CalibrationBinRecord(
        row,
        d,
        method,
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
    for method in CalibrationMethod
    for index, positives, probability, observed in (
        ((1, 1, 0.1, 0.25), (13, 4, 0.9, 1.0))
        if method is CalibrationMethod.PLATT
        else ((2, 1, 0.2, 0.25), (13, 4, 0.9, 1.0))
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
