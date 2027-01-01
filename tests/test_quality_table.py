"""Kvalita nad syntetickými predikcemi, veřejný kontrakt a ochrana původu."""

from __future__ import annotations

from dataclasses import fields, replace
from itertools import chain, product
from typing import TYPE_CHECKING, cast, get_args, get_type_hints
from unittest.mock import Mock

import pyarrow.parquet as pq
import pytest
from sklearn.metrics import confusion_matrix, f1_score

from mediparse.application.predicted_rows import PredictedRow, PredictionFile
from mediparse.application.quality_table import QualityTable
from mediparse.application.run_table import EvaluatedRow
from mediparse.domain.bootstrap import BootstrapPlan
from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.evaluation import Prediction
from mediparse.domain.input_note import InputNote
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.language import Language
from mediparse.domain.quality import (
    PatientOutcome,
    QualityEstimates,
    QualityManifest,
    QualityMetric,
    QualityRecord,
)
from mediparse.domain.run_manifest import EvaluatedFold
from mediparse.infrastructure.patient_bootstrap import PatientQualityBootstrap
from mediparse.infrastructure.quality_table import QUALITY_SCHEMA, ParquetQualityTable
from tests.manifest_support import CONTRACTS, METRIC_ROWS, evaluation_manifest
from tests.support import FixedArtifact, FixedInput

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path


def quality_step() -> tuple[QualityTable, list[InputNote]]:
    """Složí dvě evaluace tří foldů s odlišnými TP, FP a FN.

    Returns:
        Use case s paměťovými zdroji a syntetické zprávy.
    """
    notes = []
    for subject in (1, 2, 3):
        for number in range(1, subject + 3):
            labels = frozenset(
                diagnosis
                for index, diagnosis in enumerate(Diagnosis)
                if (len(notes) + index) % 2 == 0
            )
            notes.append(
                InputNote(
                    f"{subject}-DS-{number}",
                    subject,
                    Language.EN,
                    "Synthetic note.",
                    labels,
                )
            )
    rows = []
    for row_index, row_id in enumerate(("a", "b")):
        predictions = [
            Prediction(
                row_id,
                note.subject_id - 1,
                note.note_id,
                note.subject_id,
                diagnosis,
                (index + list(Diagnosis).index(diagnosis)) % 12
                in ({0, 1, 2, 4, 6}, {0, 1, 2, 3, 4, 5, 6, 8})[row_index],
                0.5,
            )
            for (index, note), diagnosis in product(enumerate(notes), Diagnosis)
        ]
        metrics = []
        for diagnosis in Diagnosis:
            truth = [diagnosis in note.labels for note in notes]
            predicted = [p.predicted for p in predictions if p.diagnosis is diagnosis]
            metrics.append(
                replace(
                    METRIC_ROWS[0],
                    row_id=row_id,
                    diagnosis=diagnosis,
                    decision=replace(
                        METRIC_ROWS[0].decision, f1=float(f1_score(truth, predicted))
                    ),
                )
            )
        manifest = evaluation_manifest().model_copy(
            update={
                "row_id": row_id,
                "metrics_sha256": ("c", "d")[row_index] * 64,
                "dataset_sha256": "e" * 64,
                "split_sha256": "f" * 64,
                "folds": tuple(
                    EvaluatedFold(
                        fold=fold,
                        training_manifest_sha256=str(fold + 1) * 64,
                        predictions_sha256=str(fold + 4) * 64,
                    )
                    for fold in range(3)
                ),
            }
        )
        files = []
        for fold in manifest.folds:
            fold_predictions = tuple(p for p in predictions if p.fold == fold.fold)
            files.append(
                PredictionFile(
                    Mock(read=Mock(return_value=fold_predictions)),
                    FixedArtifact(
                        source=f"predikce {row_id} fold {fold.fold}",
                        digest=fold.predictions_sha256,
                    ),
                )
            )
        rows.append(
            PredictedRow(
                EvaluatedRow(
                    FixedInput(
                        manifest, sha256=row_id * 64, source=f"evaluace {row_id}"
                    ),
                    Mock(read=Mock(return_value=tuple(metrics))),
                    FixedArtifact(
                        source=f"metriky {row_id}", digest=manifest.metrics_sha256
                    ),
                ),
                files,
            )
        )
    manifest = rows[0].evaluated.manifest.read().value
    return QualityTable(
        rows,
        Mock(stream=Mock(side_effect=lambda: iter(notes))),
        FixedArtifact(source="kohorta", digest=manifest.dataset_sha256),
        FixedInput(
            BootstrapPlan(resamples=2000, confidence=0.95, seed=0), sha256="8" * 64
        ),
        Mock(estimates=Mock(wraps=PatientQualityBootstrap().estimates)),
        Mock(),
        FixedArtifact(digest="9" * 64),
        Mock(capture=Mock(return_value=manifest.environment)),
        Mock(),
    ), notes


def test_estimates_match_sklearn() -> None:
    """Bodové F1 a počty FN/FP na zprávu odpovídají sklearn, nikoli počtu pacientů."""
    step, notes = quality_step()
    records = step.run()
    bootstrap_rows = cast("Mock", step.bootstrap).estimates.call_args.args[0]
    for patients in bootstrap_rows.values():
        assert {
            subject: (item.fold, item.notes) for subject, item in patients.items()
        } == {
            1: (0, 3),
            2: (1, 4),
            3: (2, 5),
        }
    labels = {note.note_id: note.labels for note in notes}
    for row in step.rows:
        row_id = row.evaluated.manifest.read().value.row_id
        predictions = list(
            chain.from_iterable(file.source.read() for file in row.predictions)
        )
        false_negatives = false_positives = 0
        for diagnosis in Diagnosis:
            truth = [
                diagnosis in labels[p.note_id]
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
        assert_diabetes_fold_range(records, predictions, labels, row_id)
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
    assert len(records) == 30


def test_records_and_manifest_preserve_lineage() -> None:
    """Zápis zachová párové odhady i celý původ různých vstupů."""
    step, _ = quality_step()
    records = step.run()
    cast("Mock", step.sink).write.assert_called_once_with(list(records))
    estimates = PatientQualityBootstrap().estimates(
        *cast("Mock", step.bootstrap).estimates.call_args.args
    )
    estimate = estimates.differences[0][0]
    evaluation = step.rows[1].evaluated.manifest.read()
    pair = next(record for record in records if record.baseline_row_id is not None)
    assert pair == QualityRecord(
        row_id="b",
        baseline_row_id="a",
        metric=QualityMetric.F1,
        diagnosis=Diagnosis.DIABETES,
        estimate=estimate.estimate,
        low=estimate.interval.low,
        high=estimate.interval.high,
        fold_min=estimate.fold_min,
        fold_max=estimate.fold_max,
        evaluation_manifest_sha256=evaluation.sha256,
        metrics_sha256=step.rows[1].evaluated.metrics_file.sha256(),
        dataset_sha256=step.cohort_file.sha256(),
        split_sha256=evaluation.value.split_sha256,
    )
    plan = step.plan.read()
    cast("Mock", step.manifest).write.assert_called_once_with(
        QualityManifest(
            bootstrap=plan.value,
            bootstrap_sha256=plan.sha256,
            dataset_sha256=step.cohort_file.sha256(),
            split_sha256=evaluation.value.split_sha256,
            evaluation_manifests={
                row.evaluated.manifest.read().value.row_id: row.evaluated.manifest.read().sha256
                for row in step.rows
            },
            quality_sha256=step.quality_file.sha256(),
            environment=step.environment.capture(),
        )
    )


def assert_diabetes_fold_range(
    records: Sequence[QualityRecord],
    predictions: Sequence[Prediction],
    labels: Mapping[str, frozenset[Diagnosis]],
    row_id: str,
) -> None:
    """Porovná rozsah tří foldů s nezávislými výpočty sklearn."""
    scores = []
    for fold in range(3):
        selected = [
            p
            for p in predictions
            if p.fold == fold and p.diagnosis is Diagnosis.DIABETES
        ]
        scores.append(
            f1_score(
                [Diagnosis.DIABETES in labels[p.note_id] for p in selected],
                [p.predicted for p in selected],
            )
        )
    result = next(
        r
        for r in records
        if r.row_id == row_id
        and r.baseline_row_id is None
        and r.diagnosis is Diagnosis.DIABETES
    )
    assert result.fold_min == pytest.approx(min(scores))
    assert result.fold_max == pytest.approx(max(scores))


@pytest.mark.parametrize(
    ("corruption", "message"),
    [
        ("cohort", "kohorta: dataset_sha256"),
        ("prediction", "predikce a fold 0: predictions_sha256"),
        ("missing-fold", "Počet souborů predikcí neodpovídá počtu foldů evaluace"),
        ("missing-note", "Počet predikcí bez zprávy v kohortě: 15\\."),
        ("patients", "Řádky mají různé pacienty, foldy nebo počty zpráv"),
        ("note-count", "Řádky mají různé pacienty, foldy nebo počty zpráv"),
        ("macro-f1", "Bodový odhad macro-F1 neodpovídá ověřeným metrikám"),
        ("f1", "Bodový odhad F1 neodpovídá ověřeným metrikám"),
    ],
)
def test_foreign_inputs_are_refused(corruption: str, message: str) -> None:
    """Cizí vstupy se odmítnou bez zápisu a bez identifikátorů v hlášce."""
    step, _ = quality_step()
    first, second = step.rows
    if corruption == "cohort":
        step = replace(
            step, cohort_file=FixedArtifact(source="kohorta", digest="0" * 64)
        )
    elif corruption == "prediction":
        first = replace(
            first,
            predictions=(
                replace(
                    first.predictions[0],
                    file=FixedArtifact(source="predikce a fold 0", digest="0" * 64),
                ),
                *first.predictions[1:],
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
                *second.predictions[1:],
            ),
        )
        if corruption == "patients":
            notes = list(step.notes.stream())
            notes.append(replace(notes[0], note_id="99-DS-1", subject_id=99))
            step = replace(step, notes=Mock(stream=Mock(return_value=iter(notes))))
    elif corruption == "note-count":
        file = second.predictions[2]
        second = replace(
            second,
            predictions=(
                *second.predictions[:2],
                replace(
                    file,
                    source=Mock(
                        read=Mock(
                            return_value=tuple(
                                p for p in file.source.read() if p.note_id != "3-DS-1"
                            )
                        )
                    ),
                ),
            ),
        )
    elif corruption == "macro-f1":
        bootstrap = PatientQualityBootstrap()

        def changed_estimates(
            rows: Mapping[str, Mapping[int, PatientOutcome]],
            pairs: Sequence[tuple[str, str]],
            plan: BootstrapPlan,
        ) -> QualityEstimates:
            result = bootstrap.estimates(rows, pairs, plan)
            return replace(
                result,
                rows=tuple(
                    tuple(
                        replace(value, estimate=0.123)
                        if value.metric is QualityMetric.MACRO_F1
                        else value
                        for value in row
                    )
                    for row in result.rows
                ),
            )

        step = replace(step, bootstrap=Mock(estimates=changed_estimates))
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
    with pytest.raises(InvalidInputError, match=message) as error:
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
                (0.902, 0.900, 0.904, 0.898, 0.906),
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
                (0.914, 0.912, 0.916, 0.910, 0.918),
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
                (0.012, 0.010, 0.014, 0.009, 0.015),
                (-0.01, -0.012, -0.008, -0.013, -0.007),
                (-0.0084, -0.0104, -0.0064, -0.0114, -0.0054),
                (-0.0184, -0.0214, -0.0154, -0.0224, -0.0144),
            ),
        ),
    )
    for metric, diagnosis, (point, low, high, fold_min, fold_max) in (
        *((QualityMetric.F1, diagnosis, values[0]) for diagnosis in Diagnosis),
        (QualityMetric.MACRO_F1, None, values[1]),
        (QualityMetric.MICRO_F1, None, values[2]),
        (QualityMetric.FALSE_NEGATIVES, None, values[3]),
        (QualityMetric.FALSE_POSITIVES, None, values[4]),
        (QualityMetric.MISMATCHES, None, values[5]),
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
