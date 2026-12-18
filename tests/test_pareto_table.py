"""Tabulka Pareto skládá ověřené náklady a zachovává nezměřené hodnoty."""

from __future__ import annotations

from dataclasses import fields, replace
from typing import TYPE_CHECKING, get_args, get_type_hints
from unittest.mock import Mock

import pyarrow.parquet as pq
import pytest

from mediparse.application.pareto_table import FoldMeasurements, ParetoRow, ParetoTable
from mediparse.application.run_table import EvaluatedRow
from mediparse.domain.costs import (
    BatchThroughput,
    GpuMeasurement,
    Latency,
    TrainingCosts,
)
from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.measurement import StepBenchmark
from mediparse.domain.pareto import ParetoRecord
from mediparse.infrastructure.decision_rule_file import load_decision_rule
from mediparse.infrastructure.pareto_table import PARETO_SCHEMA, ParquetParetoTable
from mediparse.infrastructure.run_manifest_file import load_stage_tuning_manifest
from tests.manifest_support import (
    CONTRACTS,
    METRIC_ROWS,
    evaluation_manifest,
    gpu_usage,
    inference_costs,
    inference_manifest,
    refinement_manifest,
    training_manifest,
)
from tests.support import REPOSITORY, FixedArtifact, FixedInput

if TYPE_CHECKING:
    from pathlib import Path


def pareto_row() -> ParetoRow:
    """Dva foldy s nezávisle spočítanými náklady z briefu.

    Returns:
        Dva foldy s nezávisle spočítanými náklady z briefu.
    """
    rule = load_decision_rule(REPOSITORY / "config/decision_rule.json")
    usage = gpu_usage().model_copy(
        update={
            "device": gpu_usage().device.model_copy(update={"name": rule.reference_gpu})
        }
    )
    hardware = inference_costs((usage.device,), (usage,)).hardware.model_copy(
        update={"cpu_model": rule.reference_cpu}
    )
    folds = []
    for k in range(2):
        training = training_manifest(row_id="smoketest").model_copy(update={"fold": k})
        costs = inference_costs((usage.device,), (usage,)).model_copy(
            update={
                "training_manifest_sha256": str(k + 1) * 64,
                "hardware": hardware,
                "latency": Latency(
                    samples=1000, p50_seconds=0.01, p95_seconds=(0.02, 0.04)[k]
                ),
                "batch": BatchThroughput(
                    notes=1000, seconds=(4.0, 6.0)[k], cpu_seconds=(100.0, 60.0)[k]
                ),
                "gpu": GpuMeasurement(
                    seconds=1,
                    devices=(
                        usage.model_copy(update={"energy_joules": (50.0, 30.0)[k]}),
                    ),
                ),
            }
        )
        folds.append(
            FoldMeasurements(
                FixedInput(training, sha256=str(k + 1) * 64),
                FixedInput(
                    TrainingCosts(
                        training_manifest_sha256=str(k + 1) * 64,
                        gpu=GpuMeasurement(
                            seconds=(3600, 7200)[k],
                            devices=(gpu_usage((3.6e6, 7.2e6)[k]),),
                        ),
                    )
                ),
                FixedInput(
                    StepBenchmark(
                        seconds=(100, 300)[k],
                        cpu_seconds=10,
                        max_rss_mb=(100.0, None)[k],
                    )
                ),
                FixedInput(costs),
                FixedInput(
                    inference_manifest().model_copy(
                        update={
                            "training_manifest_sha256": str(k + 1) * 64,
                            "decision_rule_sha256": "d" * 64,
                        }
                    )
                ),
                FixedInput(StepBenchmark(seconds=10, cpu_seconds=5, max_rss_mb=200)),
            )
        )
    evaluation = evaluation_manifest()
    evaluation = evaluation.model_copy(
        update={
            "folds": tuple(
                f.model_copy(update={"training_manifest_sha256": str(k + 1) * 64})
                for k, f in enumerate(evaluation.folds)
            )
        }
    )
    metrics = tuple(replace(METRIC_ROWS[0], diagnosis=d) for d in Diagnosis)
    return ParetoRow(
        EvaluatedRow(
            FixedInput(evaluation),
            Mock(read=Mock(return_value=metrics)),
            FixedArtifact(digest=evaluation.metrics_sha256),
        ),
        tuple(folds),
        FixedInput(
            refinement_manifest(tuning_trials=20, completed_trials=21, seconds=50.0),
            sha256="f" * 64,
        ),
        FixedInput(
            load_stage_tuning_manifest(
                CONTRACTS / "stage_trials/classical_trials_manifest.json"
            ).model_copy(
                update={"trials": 60, "completed_trials": 60, "seconds": 100.0}
            ),
            sha256="e" * 64,
        ),
    )


def pareto_step(row: ParetoRow) -> ParetoTable:
    """Složí use case s pravidlem referenčního stroje a dvojníkem zápisu.

    Returns:
        Složí use case s pravidlem referenčního stroje a dvojníkem zápisu.
    """
    return ParetoTable(
        (row,),
        FixedInput(
            load_decision_rule(REPOSITORY / "config/decision_rule.json"),
            sha256="d" * 64,
        ),
        Mock(),
    )


def test_pareto_aggregates_measurements() -> None:
    """Mediány foldů a součet ladění odpovídají ručnímu výpočtu."""
    step = pareto_step(pareto_row())
    (result,) = step.run()
    assert result.inference_latency_p95_seconds == pytest.approx(0.03)
    assert result.inference_notes_per_second == pytest.approx(208.3333)
    assert result.inference_joules_per_note == pytest.approx(0.265)
    assert result.training_gpu_hours == pytest.approx(1.5)
    assert result.training_gpu_energy_kwh == pytest.approx(1.5)
    assert result.training_seconds == 200
    assert result.training_max_rss_mb is None
    assert result.tuning_trials == 81
    assert result.tuning_seconds == pytest.approx(150.0)
    assert result.inference_reference_machine is True
    assert isinstance(step.sink, Mock)
    step.sink.write.assert_called_once_with((result,))


@pytest.mark.parametrize("change", ["energy", "cpu"])
def test_missing_energy_and_foreign_cpu(change: str) -> None:
    """Chybějící energie se šíří; cizí stroj zůstane označený."""
    row = pareto_row()
    fold = row.folds[1]
    costs = fold.inference_costs.read().value
    if change == "energy":
        costs = costs.model_copy(
            update={
                "gpu": costs.gpu.model_copy(
                    update={
                        "devices": (
                            costs.gpu.devices[0].model_copy(
                                update={"energy_joules": None}
                            ),
                        )
                    }
                )
            }
        )
    else:
        costs = costs.model_copy(
            update={
                "hardware": costs.hardware.model_copy(update={"cpu_model": "other"})
            }
        )
    row = replace(
        row, folds=(row.folds[0], replace(fold, inference_costs=FixedInput(costs)))
    )
    (result,) = pareto_step(row).run()
    if change == "energy":
        assert result.inference_joules_per_note is None
    else:
        assert result.inference_reference_machine is False


@pytest.mark.parametrize(
    "change",
    [
        "training_costs",
        "inference_costs",
        "inference_manifest",
        "evaluation",
        "rule",
        "refinement",
        "screening",
        "folds",
        "stage",
    ],
)
def test_pareto_refuses_foreign_lineage(change: str) -> None:
    """Jediný nesoulad řetězu původu zabrání zápisu."""
    row = pareto_row()
    fold = row.folds[0]
    if change in {"training_costs", "inference_costs", "inference_manifest"}:
        value = (
            getattr(fold, change)
            .read()
            .value.model_copy(update={"training_manifest_sha256": "0" * 64})
        )
        row = replace(
            row, folds=(replace(fold, **{change: FixedInput(value)}), row.folds[1])
        )
    elif change == "evaluation":
        row = replace(
            row,
            folds=(
                replace(
                    fold,
                    training_manifest=FixedInput(
                        fold.training_manifest.read().value, sha256="0" * 64
                    ),
                ),
                row.folds[1],
            ),
        )
    elif change == "rule":
        value = fold.inference_manifest.read().value.model_copy(
            update={"decision_rule_sha256": "0" * 64}
        )
        row = replace(
            row,
            folds=(replace(fold, inference_manifest=FixedInput(value)), row.folds[1]),
        )
    elif change == "refinement":
        row = replace(
            row, refinement=FixedInput(row.refinement.read().value, sha256="0" * 64)
        )
    elif change == "screening":
        row = replace(
            row, screening=FixedInput(row.screening.read().value, sha256="0" * 64)
        )
    elif change == "folds":
        row = replace(row, folds=row.folds[:1])
    else:
        value = (
            row
            .folds[1]
            .training_manifest.read()
            .value.model_copy(update={"stage": "networks"})
        )
        row = replace(
            row,
            folds=(
                fold,
                replace(
                    row.folds[1], training_manifest=FixedInput(value, sha256="2" * 64)
                ),
            ),
        )
    step = pareto_step(row)
    with pytest.raises(InvalidInputError):
        step.run()
    assert isinstance(step.sink, Mock)
    step.sink.write.assert_not_called()


# Pevný kontrakt záměrně obsahuje nezměřené hodnoty v druhém řádku.
PARETO_FIXTURE_ROWS = (
    ParetoRecord(
        row_id="smoketest",
        stage="classical",
        folds=2,
        macro_f1=0.8,
        evaluation_manifest_sha256="a" * 64,
        metrics_sha256="c" * 64,
        dataset_sha256="b" * 64,
        split_sha256="c" * 64,
        inference_latency_p50_seconds=0.0241,
        inference_latency_p95_seconds=0.0294,
        inference_notes_per_second=250.0,
        inference_joules_per_note=0.265,
        inference_max_rss_mb=1024.0,
        inference_gpu_memory_added_bytes=4500.0,
        inference_machines="CPU, 1\u00d7 GPU",
        inference_reference_machine=True,
        training_seconds=200.0,
        training_cpu_seconds=10.0,
        training_max_rss_mb=100.0,
        training_gpu_hours=1.5,
        training_gpu_energy_kwh=1.5,
        training_gpu_memory_added_bytes=4500.0,
        training_machines="CPU",
        tuning_trials=81,
        tuning_seconds=150.0,
        tuning_machines="CPU",
    ),
    ParetoRecord(
        row_id="other",
        stage="networks",
        folds=2,
        macro_f1=0.9,
        evaluation_manifest_sha256="a" * 64,
        metrics_sha256="c" * 64,
        dataset_sha256="b" * 64,
        split_sha256="c" * 64,
        inference_latency_p50_seconds=0.5,
        inference_latency_p95_seconds=0.8,
        inference_notes_per_second=None,
        inference_joules_per_note=None,
        inference_max_rss_mb=None,
        inference_gpu_memory_added_bytes=None,
        inference_machines="CPU",
        inference_reference_machine=False,
        training_seconds=300.0,
        training_cpu_seconds=None,
        training_max_rss_mb=None,
        training_gpu_hours=0.0,
        training_gpu_energy_kwh=None,
        training_gpu_memory_added_bytes=None,
        training_machines="CPU",
        tuning_trials=81,
        tuning_seconds=150.0,
        tuning_machines="CPU",
    ),
)


def test_pareto_fixture_matches_writer(tmp_path: Path) -> None:
    """Fixture pro R přesně odpovídá bajtům zapisovače i jeho schématu."""
    path = tmp_path / "pareto.parquet"
    ParquetParetoTable(path).write(PARETO_FIXTURE_ROWS)
    assert path.read_bytes() == (CONTRACTS / "pareto.parquet").read_bytes()
    assert pq.read_schema(path).equals(PARETO_SCHEMA)


def test_pareto_schema_nullability_matches_record() -> None:
    """Jen volitelná pole záznamu smějí mít v kontraktu NULL."""
    hints = get_type_hints(ParetoRecord)
    assert {f.name for f in PARETO_SCHEMA if f.nullable} == {
        f.name for f in fields(ParetoRecord) if type(None) in get_args(hints[f.name])
    }
