"""Kvalita nad syntetickými predikcemi, veřejný kontrakt a ochrana původu."""

from __future__ import annotations

from dataclasses import fields, replace
from typing import TYPE_CHECKING, cast, get_args, get_type_hints
from unittest.mock import Mock

import pyarrow.parquet as pq
import pytest
from sklearn.metrics import confusion_matrix, f1_score

from mediparse.application.quality_table import PredictionFile, QualityRow, QualityTable
from mediparse.application.run_table import EvaluatedRow
from mediparse.domain.bootstrap import BootstrapPlan
from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.evaluation import Prediction
from mediparse.domain.input_note import InputNote
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.language import Language
from mediparse.domain.quality import QualityMetric, QualityRecord
from mediparse.infrastructure.patient_bootstrap import PatientQualityBootstrap
from mediparse.infrastructure.quality_table import QUALITY_SCHEMA, ParquetQualityTable
from tests.manifest_support import CONTRACTS, METRIC_ROWS, evaluation_manifest
from tests.support import FixedArtifact, FixedInput

if TYPE_CHECKING:
    from pathlib import Path


def quality_step() -> tuple[QualityTable, list[InputNote]]:
    """Složí dvě evaluace nad třemi pacienty s různým počtem zpráv.

    Returns:
        Use case s paměťovými zdroji a syntetické zprávy.
    """
    notes = [
        InputNote(
            f"{subject}-DS-{number}",
            subject,
            Language.EN,
            "Synthetic note.",
            frozenset(
                d for index, d in enumerate(Diagnosis) if (number + subject + index) % 2
            ),
        )
        for subject in (1, 2, 3)
        for number in range(1, subject + 1)
    ]
    rows = []
    for row_index, row_id in enumerate(("a", "b")):
        predictions = [
            Prediction(
                row_id,
                note.subject_id % 2,
                note.note_id,
                note.subject_id,
                diagnosis,
                (index + row_index) % 3 != 0,
                0.5,
            )
            for index, note in enumerate(notes)
            for diagnosis in Diagnosis
        ]
        metrics = tuple(
            replace(
                METRIC_ROWS[0],
                row_id=row_id,
                diagnosis=diagnosis,
                decision=replace(
                    METRIC_ROWS[0].decision,
                    f1=float(
                        f1_score(
                            [diagnosis in note.labels for note in notes],
                            [
                                p.predicted
                                for p in predictions
                                if p.diagnosis is diagnosis
                            ],
                        )
                    ),
                ),
            )
            for diagnosis in Diagnosis
        )
        manifest = evaluation_manifest().model_copy(update={"row_id": row_id})
        rows.append(
            QualityRow(
                EvaluatedRow(
                    FixedInput(manifest),
                    Mock(read=Mock(return_value=metrics)),
                    FixedArtifact(digest=manifest.metrics_sha256),
                ),
                tuple(
                    PredictionFile(
                        Mock(
                            read=Mock(
                                return_value=tuple(
                                    p for p in predictions if p.fold == fold.fold
                                )
                            )
                        ),
                        FixedArtifact(digest=fold.predictions_sha256),
                    )
                    for fold in manifest.folds
                ),
            )
        )
    manifest = rows[0].evaluated.manifest.read().value
    return QualityTable(
        rows,
        Mock(stream=Mock(side_effect=lambda: iter(notes))),
        FixedArtifact(digest=manifest.dataset_sha256),
        FixedInput(BootstrapPlan(resamples=2000, confidence=0.95, seed=0)),
        PatientQualityBootstrap(),
        Mock(),
        FixedArtifact(),
        Mock(capture=Mock(return_value=manifest.environment)),
        Mock(),
    ), notes


def test_estimates_match_sklearn() -> None:
    """Bodové F1 a počty FN/FP na zprávu odpovídají sklearn, nikoli počtu pacientů."""
    step, notes = quality_step()
    records = step.run()
    for row in step.rows:
        row_id = row.evaluated.manifest.read().value.row_id
        predictions = [p for file in row.predictions for p in file.source.read()]
        false_negatives = false_positives = 0
        for diagnosis in Diagnosis:
            truth = [
                diagnosis
                in next(note for note in notes if note.note_id == p.note_id).labels
                for p in predictions
                if p.diagnosis is diagnosis
            ]
            predicted = [p.predicted for p in predictions if p.diagnosis is diagnosis]
            result = next(
                r
                for r in records
                if r.row_id == row_id
                and r.baseline_row_id is None
                and r.diagnosis is diagnosis
            )
            assert result.estimate == pytest.approx(f1_score(truth, predicted))
            _, fp, fn, _ = confusion_matrix(
                truth, predicted, labels=[False, True]
            ).ravel()
            false_negatives += fn
            false_positives += fp
        for metric, expected in (
            (QualityMetric.FALSE_NEGATIVES, false_negatives),
            (QualityMetric.FALSE_POSITIVES, false_positives),
        ):
            result = next(
                r
                for r in records
                if r.row_id == row_id
                and r.baseline_row_id is None
                and r.metric is metric
            )
            assert result.estimate == pytest.approx(expected / len(notes))
    assert len(records) == 27
    cast("Mock", step.sink).write.assert_called_once()
    cast("Mock", step.manifest).write.assert_called_once()


@pytest.mark.parametrize(
    "corruption",
    ["cohort", "prediction", "missing-fold", "missing-note", "patients", "f1"],
)
def test_foreign_inputs_are_refused(corruption: str) -> None:
    """Cizí vstupy se odmítnou bez zápisu a bez identifikátorů v hlášce."""
    step, _ = quality_step()
    first, second = step.rows
    if corruption == "cohort":
        step = replace(step, cohort_file=FixedArtifact(digest="0" * 64))
    elif corruption == "prediction":
        first = replace(
            first,
            predictions=(
                replace(first.predictions[0], file=FixedArtifact(digest="0" * 64)),
                first.predictions[1],
            ),
        )
    elif corruption == "missing-fold":
        first = replace(first, predictions=first.predictions[:1])
    elif corruption in {"missing-note", "patients"}:
        file = second.predictions[0]
        predictions = file.source.read()
        changed = tuple(
            replace(p, note_id="99-DS-1", subject_id=99) for p in predictions
        )
        second = replace(
            second,
            predictions=(
                replace(file, source=Mock(read=Mock(return_value=changed))),
                second.predictions[1],
            ),
        )
        if corruption == "patients":
            notes = list(step.notes.stream())
            notes.append(replace(notes[0], note_id="99-DS-1", subject_id=99))
            step = replace(step, notes=Mock(stream=Mock(return_value=iter(notes))))
    else:
        metrics = tuple(
            replace(m, decision=replace(m.decision, f1=0.123))
            for m in first.evaluated.metrics.read()
        )
        first = replace(
            first,
            evaluated=replace(
                first.evaluated, metrics=Mock(read=Mock(return_value=metrics))
            ),
        )
    step = replace(step, rows=(first, second))
    with pytest.raises(InvalidInputError) as error:
        step.run()
    assert "99-DS-1" not in str(error.value)
    assert "subject_id" not in str(error.value)
    assert "note_id" not in str(error.value)
    cast("Mock", step.sink).write.assert_not_called()
    cast("Mock", step.manifest).write.assert_not_called()


QUALITY_FIXTURE_ROWS = tuple(
    QualityRecord(
        row,
        baseline,
        metric,
        diagnosis,
        point,
        low,
        high,
        fold_min,
        fold_max,
        "a" * 64,
        "c" * 64,
        "b" * 64,
        "c" * 64,
    )
    for row, baseline, values in (
        (
            "smoketest",
            None,
            (
                (0.9, 0.89, 0.91, 0.88, 0.92),
                (0.879, 0.877, 0.881, 0.875, 0.883),
                (0.08, 0.078, 0.082, 0.076, 0.084),
                (0.069, 0.067, 0.071, 0.065, 0.073),
                (0.149, 0.146, 0.152, 0.143, 0.155),
            ),
        ),
        (
            "other",
            None,
            (
                (0.91, 0.9, 0.92, 0.89, 0.93),
                (0.894, 0.892, 0.896, 0.889, 0.899),
                (0.07, 0.068, 0.072, 0.066, 0.074),
                (0.0606, 0.0586, 0.0626, 0.0566, 0.0646),
                (0.1306, 0.1276, 0.1336, 0.1246, 0.1366),
            ),
        ),
        (
            "other",
            "smoketest",
            (
                (0.01, 0.008, 0.012, 0.007, 0.013),
                (0.015, 0.013, 0.017, 0.012, 0.018),
                (-0.01, -0.012, -0.008, -0.013, -0.007),
                (-0.0084, -0.0104, -0.0064, -0.0114, -0.0054),
                (-0.0184, -0.0214, -0.0154, -0.0224, -0.0144),
            ),
        ),
    )
    for metric, diagnosis, (point, low, high, fold_min, fold_max) in (
        *((QualityMetric.F1, diagnosis, values[0]) for diagnosis in Diagnosis),
        (QualityMetric.MACRO_F1, None, values[1]),
        (QualityMetric.FALSE_NEGATIVES, None, values[2]),
        (QualityMetric.FALSE_POSITIVES, None, values[3]),
        (QualityMetric.MISMATCHES, None, values[4]),
    )
)


def test_quality_fixture_matches_writer(tmp_path: Path) -> None:
    """Fixture pro R přesně odpovídá bajtům zapisovače Pythonu."""
    output = tmp_path / "quality.parquet"
    ParquetQualityTable(output).write(QUALITY_FIXTURE_ROWS)
    assert output.read_bytes() == (CONTRACTS / "quality.parquet").read_bytes()
    assert pq.read_schema(output) == QUALITY_SCHEMA


def test_quality_schema_nullability_matches_record() -> None:
    """Nullable sloupce kontraktu odpovídají volitelným polím záznamu."""
    hints = get_type_hints(QualityRecord, localns={"Diagnosis": Diagnosis})
    assert [field.name for field in fields(QualityRecord)] == QUALITY_SCHEMA.names
    for field in QUALITY_SCHEMA:
        assert field.nullable == (type(None) in get_args(hints[field.name]))
