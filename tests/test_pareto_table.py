"""Tabulka Pareto skládá ověřené náklady a zachovává nezměřené hodnoty."""

from __future__ import annotations

from dataclasses import fields, replace
from operator import attrgetter
from typing import TYPE_CHECKING, cast, get_args, get_type_hints
from unittest.mock import Mock

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from mediparse.application.pareto_table import (
    FoldMeasurements,
    InferenceMeasurement,
    ParetoRow,
    ParetoTable,
)
from mediparse.application.run_table import EvaluatedRow
from mediparse.domain.costs import (
    BatchThroughput,
    ColdStart,
    GpuMeasurement,
    Latency,
    ModelSize,
    TrainingCosts,
)
from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.identity import Fold, RowId, StageName
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.matrix import Ablation
from mediparse.domain.measurement import StepBenchmark
from mediparse.domain.pareto import CostComparison, CostFold, ParetoRecord
from mediparse.domain.representation import Device
from mediparse.domain.total_cost import BreakEven, CostModel
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.entrypoints.pareto_table import ParetoTablePaths, run
from mediparse.infrastructure.cost_comparisons import (
    COST_COMPARISONS_SCHEMA,
    ParquetCostComparisons,
)
from mediparse.infrastructure.cost_folds import COST_FOLDS_SCHEMA, ParquetCostFolds
from mediparse.infrastructure.file_digest import file_sha256
from mediparse.infrastructure.json_file import write_model
from mediparse.infrastructure.measurement_files import (
    load_inference_costs,
    load_inference_manifest,
)
from mediparse.infrastructure.measurement_protocol_file import load_measurement_protocol
from mediparse.infrastructure.metrics_table import ParquetMetricsTable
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
    from collections.abc import Callable
    from pathlib import Path


def pareto_row() -> ParetoRow:
    """Dva foldy s nezávisle spočítanými náklady z briefu.

    Returns:
        Řádek s úplným řetězem otisků a dvěma měřeními.
    """
    protocol = load_measurement_protocol(
        REPOSITORY / "config/measurement_protocol.json"
    )
    usage = gpu_usage().model_copy(
        update={
            "device": gpu_usage().device.model_copy(
                update={"name": protocol.reference_gpu}
            )
        }
    )
    hardware = inference_costs((usage.device,), (usage,)).hardware.model_copy(
        update={"cpu_model": protocol.reference_cpu}
    )
    folds = []
    for k in range(2):
        training = training_manifest(row_id="smoketest").model_copy(update={"fold": k})
        costs = inference_costs((usage.device,), (usage,)).model_copy(
            update={
                "device": "cuda",
                "training_manifest_sha256": str(k + 1) * 64,
                "hardware": hardware,
                "size": ModelSize(file_bytes=(1000, 3000)[k], parameters=(10, 30)[k]),
                "cold_start": ColdStart(
                    load_seconds=(1.0, 3.0)[k],
                    first_call_seconds=(0.5, 0.7)[k],
                    gpu=GpuMeasurement(
                        seconds=1.0,
                        devices=(
                            gpu_usage(
                                start=(50, 100)[k],
                                peak=(450, 1200)[k],
                                device=usage.device,
                            ),
                        ),
                    ),
                ),
                "latency": Latency(
                    samples=1000, p50_seconds=0.01, p95_seconds=(0.02, 0.04)[k]
                ),
                "batch": BatchThroughput(
                    notes=1000,
                    seconds=(4.0, 6.0)[k],
                    cpu_package_joules=(281.25, 168.75)[k],
                ),
                "gpu": GpuMeasurement(
                    seconds=1,
                    devices=(
                        usage.model_copy(
                            update={
                                "energy_joules": (50.0, 30.0)[k],
                                "memory_used_start_bytes": (100, 300)[k],
                                "memory_used_peak_bytes": (500, 1100)[k],
                            }
                        ),
                    ),
                ),
            }
        )
        folds.append(
            FoldMeasurements(
                FixedInput(training, sha256=str(k + 1) * 64, source=f"training-{k}"),
                FixedInput(
                    TrainingCosts(
                        training_manifest_sha256=str(k + 1) * 64,
                        gpu=GpuMeasurement(
                            seconds=(3600, 7200)[k],
                            devices=(
                                gpu_usage((3.6e6, 7.2e6)[k]).model_copy(
                                    update={
                                        "memory_used_start_bytes": (1000, 2000)[k],
                                        "memory_used_peak_bytes": (3000, 6000)[k],
                                    }
                                ),
                            ),
                        ),
                    ),
                    source=f"training-costs-{k}",
                ),
                FixedInput(
                    StepBenchmark(
                        seconds=(100, 300)[k],
                        cpu_seconds=(10, 30)[k],
                        max_rss_mb=(1000, 3000)[k],
                    )
                ),
                InferenceMeasurement(
                    FixedInput(costs, source=f"inference-costs-{k}"),
                    FixedInput(
                        inference_manifest().model_copy(
                            update={
                                "training_manifest_sha256": str(k + 1) * 64,
                                "decision_rule_sha256": "d" * 64,
                            }
                        ),
                        source=f"inference-manifest-{k}",
                    ),
                ),
                FixedInput(
                    StepBenchmark(seconds=10, cpu_seconds=5, max_rss_mb=(200, 400)[k])
                ),
                None,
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
    metrics = tuple(
        replace(
            METRIC_ROWS[0],
            diagnosis=d,
            test_positives=12,
            decision=replace(METRIC_ROWS[0].decision, recall=0.75, accuracy=0.875),
        )
        for d in Diagnosis
    )
    return ParetoRow(
        EvaluatedRow(
            FixedInput(evaluation, source="evaluation"),
            Mock(read=Mock(return_value=metrics)),
            FixedArtifact(digest=evaluation.metrics_sha256),
        ),
        tuple(folds),
        FixedInput(
            refinement_manifest(tuning_trials=20, completed_trials=21, seconds=50.0),
            sha256="f" * 64,
            source="refinement",
        ),
        FixedInput(
            load_stage_tuning_manifest(
                CONTRACTS / "stage_trials/classical_trials_manifest.json"
            ).model_copy(
                update={"trials": 60, "completed_trials": 60, "seconds": 100.0}
            ),
            sha256="e" * 64,
            source="screening",
        ),
    )


def pareto_step(row: ParetoRow) -> tuple[ParetoTable, Mock]:
    """Složí use case s protokolem měření referenčního stroje a dvojníkem zápisu.

    Returns:
        Use case s pevným otiskem protokolu měření a dvojníkem zapisovače.
    """
    sink = Mock()
    return ParetoTable(
        (row,),
        FixedInput(
            load_measurement_protocol(REPOSITORY / "config/measurement_protocol.json"),
            sha256="d" * 64,
        ),
        FixedInput(
            CostModel(
                cpu_watts_per_core={"Synthetic CPU": 3600.0},
                electricity_czk_per_kwh=7.0,
                electricity_kg_co2_per_kwh=0.36,
                reference_row="smoketest",
                electricity_czk_per_kwh_min=3.6,
                electricity_czk_per_kwh_max=10.8,
            ),
            sha256="e" * 64,
            source="cost_model.json",
        ),
        sink,
        Mock(),
        Mock(),
    ), sink


def fold_write(step: ParetoTable) -> Mock:
    """Vrátí dvojník zápisu foldů use casu.

    Returns:
        Mock metody zápisu foldů.
    """
    return cast("Mock", step.fold_sink).write


def test_pareto_aggregates_measurements(caplog: pytest.LogCaptureFixture) -> None:
    """Mediány foldů a součet ladění odpovídají ručnímu výpočtu."""
    caplog.set_level("INFO", logger="mediparse.application.pareto_table")
    step, sink = pareto_step(pareto_row())
    (result,) = step.run()
    assert result.inference_latency_p95_seconds == pytest.approx(0.03)
    assert result.inference_notes_per_second == pytest.approx(208.3333)
    assert result.inference_joules_per_note == pytest.approx(0.265)
    assert result.training_gpu_hours == pytest.approx(1.5)
    assert result.training_gpu_energy_kwh == pytest.approx(1.5)
    assert result.training_energy_kwh == pytest.approx(1.52)
    assert result.training_cost_czk == pytest.approx(10.64)
    assert result.training_kg_co2 == pytest.approx(0.5472)
    assert result.inference_kg_co2_per_note == pytest.approx(2.65e-8)
    assert result.inference_cost_czk_per_note == pytest.approx(5.152778e-7)
    assert result.operation_matches_training_notes == pytest.approx(20649056.6)
    assert result.break_even == BreakEven.EQUAL
    assert result.break_even_notes is None
    assert result.cost_model_sha256 == "e" * 64
    assert result.training_seconds == 200
    assert result.inference_max_rss_mb == pytest.approx(300.0)
    assert result.inference_gpu_memory_with_model_bytes == pytest.approx(775.0)
    assert result.inference_model_bytes == pytest.approx(2000.0)
    assert result.inference_parameters == pytest.approx(20.0)
    assert result.inference_cold_start_seconds == pytest.approx(2.6)
    assert result.training_cpu_seconds == pytest.approx(20.0)
    assert result.training_max_rss_mb == pytest.approx(2000.0)
    assert result.training_gpu_memory_added_bytes == pytest.approx(3000.0)
    assert result.tuning_trials == 81
    assert result.tuning_seconds == pytest.approx(150.0)
    assert result.inference_reference_machine is True
    sink.write.assert_called_once_with((result,))
    assert [
        (record.name, record.levelname, record.message) for record in caplog.records
    ] == [
        (
            "mediparse.application.pareto_table",
            "INFO",
            "Zapsána tabulka kvality a nákladů: 1 řádků.",
        )
    ]


@pytest.mark.parametrize(
    ("costs_field", "energy_field"),
    [
        ("inference.costs", "inference_joules_per_note"),
        ("training_costs", "training_gpu_energy_kwh"),
    ],
)
def test_missing_energy_propagates(costs_field: str, energy_field: str) -> None:
    """Chybějící čítač jediného foldu znamená nezměřenou energii řádku."""
    row = _with_gpu_energy(pareto_row(), costs_field, 1, None)
    step, _ = pareto_step(row)
    (result,) = step.run()
    assert getattr(result, energy_field) is None


def test_foreign_cpu_is_not_reference_machine() -> None:
    """Odlišné CPU jediného foldu označí celý řádek jako nereferenční."""
    row = pareto_row()
    hardware = row.folds[1].inference.costs.read().value.hardware
    row = _changed_fold_input(
        row,
        "inference.costs",
        index=1,
        hardware=hardware.model_copy(update={"cpu_model": "other"}),
    )
    step, _ = pareto_step(row)
    (result,) = step.run()
    assert result.inference_reference_machine is False


def _changed_fold_input(
    row: ParetoRow, name: str, *, index: int = 0, **changes: object
) -> ParetoRow:
    fold = row.folds[index]
    loaded = attrgetter(name)(fold).read()
    changed = FixedInput(
        loaded.value.model_copy(update=changes),
        sha256=loaded.sha256,
        source=loaded.source,
    )
    folds = list(row.folds)
    parent, _, field = name.rpartition(".")
    folds[index] = (
        replace(fold, inference=replace(fold.inference, **{field: changed}))
        if parent
        else replace(fold, **{field: changed})
    )
    return replace(row, folds=tuple(folds))


def _with_gpu_energy(
    row: ParetoRow, field: str, index: int, joules: float | None
) -> ParetoRow:
    gpu = attrgetter(field)(row.folds[index]).read().value.gpu
    return _changed_fold_input(
        row,
        field,
        index=index,
        gpu=gpu.model_copy(
            update={
                "devices": (
                    gpu.devices[0].model_copy(update={"energy_joules": joules}),
                )
            }
        ),
    )


def _foreign_evaluated_training(row: ParetoRow) -> ParetoRow:
    loaded = row.evaluated.manifest.read()
    first, *rest = loaded.value.folds
    changed = loaded.value.model_copy(
        update={
            "folds": (
                first.model_copy(update={"training_manifest_sha256": "0" * 64}),
                *rest,
            )
        }
    )
    return replace(
        row,
        evaluated=replace(
            row.evaluated,
            manifest=FixedInput(changed, sha256=loaded.sha256, source=loaded.source),
        ),
    )


def _foreign_training_row(row: ParetoRow) -> ParetoRow:
    for index in range(len(row.folds)):
        row = _changed_fold_input(
            row, "training_manifest", index=index, row_id="foreign"
        )
    return row


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (
            lambda row: _changed_fold_input(
                row, "training_costs", training_manifest_sha256="0" * 64
            ),
            "training-costs-0: training_manifest_sha256",
        ),
        (
            lambda row: _changed_fold_input(
                row, "inference.costs", training_manifest_sha256="0" * 64
            ),
            "inference-costs-0: training_manifest_sha256",
        ),
        (
            lambda row: _changed_fold_input(
                row, "inference.manifest", training_manifest_sha256="0" * 64
            ),
            "inference-manifest-0: training_manifest_sha256",
        ),
        (_foreign_evaluated_training, "evaluation: training_manifest_sha256"),
        (_foreign_training_row, "training-0: row_id"),
        (
            lambda row: _changed_fold_input(
                row, "inference.manifest", decision_rule_sha256="0" * 64
            ),
            "inference-manifest-0: decision_rule_sha256",
        ),
        (
            lambda row: replace(
                row,
                refinement=FixedInput(
                    row.refinement.read().value, sha256="0" * 64, source="refinement"
                ),
            ),
            "training-0: refinement_sha256",
        ),
        (
            lambda row: replace(
                row,
                screening=FixedInput(
                    row.screening.read().value, sha256="0" * 64, source="screening"
                ),
            ),
            "refinement: stage_manifest_sha256",
        ),
        (
            lambda row: replace(row, folds=row.folds[:1]),
            "evaluation: Manifesty tréninku mají foldy",
        ),
        (
            lambda row: _changed_fold_input(
                row, "training_manifest", index=1, stage="networks"
            ),
            "evaluation: Fold 1.*stage",
        ),
    ],
    ids=[
        "training-costs",
        "inference-costs",
        "inference-manifest",
        "evaluation",
        "row-id",
        "protocol",
        "refinement",
        "screening",
        "folds",
        "stage",
    ],
)
def test_pareto_refuses_foreign_lineage(
    change: Callable[[ParetoRow], ParetoRow], message: str
) -> None:
    """Jediný nesoulad pojmenuje pole i zdroj a zabrání zápisu."""
    step, sink = pareto_step(change(pareto_row()))
    with pytest.raises(InvalidInputError, match=message):
        step.run()
    sink.write.assert_not_called()
    fold_write(step).assert_not_called()
    cast("Mock", step.comparison_sink).write.assert_not_called()


# Pevný kontrakt záměrně obsahuje nezměřené hodnoty v druhém řádku.
PARETO_FIXTURE_ROWS = (
    ParetoRecord(
        row_id="smoketest",
        stage="classical",
        ablation=None,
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
        inference_gpu_memory_with_model_bytes=4500.0,
        inference_model_bytes=2097152.0,
        inference_parameters=1_500_000.0,
        inference_cold_start_seconds=1.25,
        inference_machines="CPU, 1\u00d7 GPU",
        inference_reference_machine=True,
        training_seconds=200.0,
        training_cpu_seconds=10.0,
        training_max_rss_mb=100.0,
        training_gpu_hours=1.5,
        training_gpu_energy_kwh=1.5,
        training_gpu_memory_added_bytes=4500.0,
        training_machines="CPU",
        training_energy_kwh=1.52,
        training_cost_czk=10.64,
        training_kg_co2=0.5472,
        inference_cost_czk_per_note=5e-7,
        inference_kg_co2_per_note=2.5e-8,
        false_negatives_per_note=0.375,
        false_positives_per_note=0.25,
        operation_matches_training_notes=2e7,
        break_even=BreakEven.EQUAL,
        break_even_notes=None,
        cost_model_sha256="e" * 64,
        tuning_trials=81,
        tuning_seconds=150.0,
        tuning_machines="CPU",
    ),
    ParetoRecord(
        row_id="other",
        stage="networks",
        ablation=Ablation.STRIP,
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
        inference_gpu_memory_with_model_bytes=None,
        inference_model_bytes=536870912.0,
        inference_parameters=2_000_000.0,
        inference_cold_start_seconds=3.5,
        inference_machines="CPU",
        inference_reference_machine=False,
        training_seconds=300.0,
        training_cpu_seconds=None,
        training_max_rss_mb=None,
        training_gpu_hours=0.0,
        training_gpu_energy_kwh=None,
        training_gpu_memory_added_bytes=None,
        training_machines="CPU",
        training_energy_kwh=None,
        training_cost_czk=None,
        training_kg_co2=None,
        inference_cost_czk_per_note=None,
        inference_kg_co2_per_note=None,
        false_negatives_per_note=0.375,
        false_positives_per_note=0.25,
        operation_matches_training_notes=None,
        break_even=None,
        break_even_notes=None,
        cost_model_sha256="e" * 64,
        tuning_trials=81,
        tuning_seconds=150.0,
        tuning_machines="CPU",
    ),
)


COST_FOLDS_FIXTURE_ROWS = tuple(
    CostFold(
        row_id="smoketest",
        ablation=None,
        fold=k,
        device="cuda",
        evaluation_manifest_sha256="a" * 64,
        metrics_sha256="c" * 64,
        dataset_sha256="b" * 64,
        split_sha256="c" * 64,
        inference_latency_p50_seconds=0.01,
        inference_latency_p95_seconds=(0.02, 0.04)[k],
        inference_notes_per_second=(250.0, 166.6667)[k],
        inference_joules_per_note=(0.33125, 0.19875)[k],
        inference_cost_czk_per_note=(6.440972e-7, 3.864583e-7)[k],
        inference_cost_czk_per_note_min_price=(3.3125e-7, 1.9875e-7)[k],
        inference_cost_czk_per_note_max_price=(9.9375e-7, 5.9625e-7)[k],
        cost_model_sha256="e" * 64,
    )
    for k in range(2)
)
COST_FOLDS_FIXTURE_ROWS += (
    replace(
        COST_FOLDS_FIXTURE_ROWS[0],
        row_id="other",
        device="cpu",
        ablation=Ablation.STRIP,
        inference_notes_per_second=None,
        inference_joules_per_note=None,
        inference_cost_czk_per_note=None,
        inference_cost_czk_per_note_min_price=None,
        inference_cost_czk_per_note_max_price=None,
    ),
)

COST_FOLDS_FIXTURE_ROWS += (
    replace(
        COST_FOLDS_FIXTURE_ROWS[0],
        device="cpu",
        inference_latency_p50_seconds=0.005,
        inference_latency_p95_seconds=0.008,
        inference_notes_per_second=500.0,
        inference_joules_per_note=0.1225,
        inference_cost_czk_per_note=2.381944e-7,
        inference_cost_czk_per_note_min_price=1.225e-7,
        inference_cost_czk_per_note_max_price=3.675e-7,
    ),
)


COST_COMPARISONS_FIXTURE_ROWS = (
    CostComparison(
        "other",
        "smoketest",
        2.5e-7,
        1.25e-5,
        None,
        6.25e-6,
        "a" * 64,
        "c" * 64,
        "a" * 64,
        "c" * 64,
        "b" * 64,
        "c" * 64,
        "e" * 64,
    ),
)


@pytest.mark.parametrize(
    ("name", "writer", "records", "schema"),
    [
        ("pareto", ParquetParetoTable, PARETO_FIXTURE_ROWS, PARETO_SCHEMA),
        ("cost_folds", ParquetCostFolds, COST_FOLDS_FIXTURE_ROWS, COST_FOLDS_SCHEMA),
        (
            "cost_comparisons",
            ParquetCostComparisons,
            COST_COMPARISONS_FIXTURE_ROWS,
            COST_COMPARISONS_SCHEMA,
        ),
    ],
)
def test_pareto_fixture_matches_writer(
    tmp_path: Path, name: str, writer: type, records: tuple, schema: pa.Schema
) -> None:
    """Fixture pro R přesně odpovídá bajtům zapisovače i jeho schématu."""
    path = tmp_path / f"{name}.parquet"
    writer(path).write(records)
    assert path.read_bytes() == (CONTRACTS / f"{name}.parquet").read_bytes()
    assert pq.read_schema(path).equals(schema)


@pytest.mark.parametrize(
    ("record", "schema"),
    [
        (ParetoRecord, PARETO_SCHEMA),
        (CostFold, COST_FOLDS_SCHEMA),
        (CostComparison, COST_COMPARISONS_SCHEMA),
    ],
)
def test_pareto_schema_nullability_matches_record(
    record: type[ParetoRecord | CostFold | CostComparison], schema: pa.Schema
) -> None:
    """Jen volitelná pole záznamu smějí mít v kontraktu NULL."""
    hints = get_type_hints(
        record,
        localns={
            "Fold": Fold,
            "RowId": RowId,
            "StageName": StageName,
            "BreakEven": BreakEven,
            "Ablation": Ablation,
            "Device": Device,
        },
    )
    assert {f.name for f in schema if f.nullable} == {
        f.name for f in fields(record) if type(None) in get_args(hints[f.name])
    }


def write_pareto_inputs(root: Path) -> ParetoTablePaths:
    """Zapíše platný dvoufoldový experiment podle konvence cest.

    Returns:
        Cesty entrypointu k syntetickému experimentu.
    """
    row = pareto_row()
    experiment = root / "experiment"
    row_dir = experiment / "smoketest"
    screening = root / "screening/classical_trials_manifest.json"
    refinement = root / "refinement/classical_manifest.json"
    protocol = root / "protocol.json"
    cost_model = root / "cost_model.json"
    write_model(cost_model, pareto_step(row)[0].cost_model.read().value)
    write_model(protocol, pareto_step(row)[0].protocol.read().value)
    write_model(screening, row.screening.read().value)
    write_model(
        refinement,
        row.refinement.read().value.model_copy(
            update={"stage_manifest_sha256": file_sha256(screening)}
        ),
    )
    metrics = row_dir / "metrics.parquet"
    ParquetMetricsTable(metrics).write(row.evaluated.metrics.read())
    evaluated_folds = []
    for k, fold in enumerate(row.folds):
        fold_dir = row_dir / f"fold-{k}"
        training = fold.training_manifest.read().value.model_copy(
            update={"refinement_sha256": file_sha256(refinement)}
        )
        training_path = fold_dir / "run_manifest.json"
        write_model(training_path, training)
        digest = file_sha256(training_path)
        for name, value in [
            ("training_costs", fold.training_costs.read().value),
            ("inference_costs", fold.inference.costs.read().value),
            ("inference_manifest", fold.inference.manifest.read().value),
        ]:
            changes = {"training_manifest_sha256": digest}
            if name == "inference_manifest":
                changes["decision_rule_sha256"] = file_sha256(protocol)
            write_model(fold_dir / f"{name}.json", value.model_copy(update=changes))
        benchmarks = fold_dir / "benchmarks"
        benchmarks.mkdir()
        for name in ("train", "infer"):
            (benchmarks / f"{name}_model.tsv").write_text(
                "s\tmax_rss\tcpu_time\n100\t200\t10\n", encoding="utf-8"
            )
        evaluated_folds.append(
            row.evaluated.manifest
            .read()
            .value.folds[k]
            .model_copy(update={"training_manifest_sha256": digest})
        )
    write_model(
        row_dir / "evaluation_manifest.json",
        row.evaluated.manifest.read().value.model_copy(
            update={
                "metrics_sha256": file_sha256(metrics),
                "folds": tuple(evaluated_folds),
            }
        ),
    )
    return ParetoTablePaths(
        experiment=experiment,
        results=root,
        refinements={"smoketest": root / "refinement/classical_manifest.json"},
        rows={"smoketest": "classical"},
        cpu_rows=frozenset(),
        folds=(0, 1),
        protocol=protocol,
        cost_model=cost_model,
        output=experiment / "pareto.parquet",
        cost_folds=experiment / "cost_folds.parquet",
        cost_comparisons=experiment / "cost_comparisons.parquet",
    )


def test_entrypoint_writes_pareto_and_refuses_foreign_costs(tmp_path: Path) -> None:
    """Platný experiment se zapíše, náklady z jiného běhu se odmítnou."""
    paths = write_pareto_inputs(tmp_path)
    assert run(paths=paths) is ExitCode.OK
    assert pq.read_table(paths.output).num_rows == 1
    costs_path = paths.experiment / "smoketest/fold-1/inference_costs.json"
    write_model(
        costs_path,
        load_inference_costs(costs_path).model_copy(
            update={"training_manifest_sha256": "0" * 64}
        ),
    )
    refused = replace(
        paths,
        output=tmp_path / "refused.parquet",
        cost_folds=tmp_path / "refused-folds.parquet",
        cost_comparisons=tmp_path / "refused-comparisons.parquet",
    )
    assert run(paths=refused) is ExitCode.REFUSED
    assert not refused.output.exists()
    assert not refused.cost_folds.exists()
    assert not refused.cost_comparisons.exists()


def test_pareto_table_reads_public_results_in_guarded_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Veřejné agregáty se čtou i v prostředí s aktivní stráží dat."""
    paths = write_pareto_inputs(tmp_path)
    monkeypatch.setenv("CI", "true")
    assert not list(tmp_path.rglob("synthetic.json"))
    assert run(paths=paths) is ExitCode.OK
    assert paths.output.is_file()


def test_missing_training_rss_propagates() -> None:
    """Chybějící benchmark paměti jediného foldu nezmizí z mediánu."""
    row = _changed_fold_input(
        pareto_row(), "training_benchmark", index=1, max_rss_mb=None
    )
    step, _ = pareto_step(row)
    (result,) = step.run()
    assert result.training_max_rss_mb is None


def test_unknown_training_cpu(caplog: pytest.LogCaptureFixture) -> None:
    """Neznámé CPU zachová jen cenu provozu a use case ho pojmenuje."""
    caplog.set_level("WARNING", logger="mediparse.application.pareto_table")
    row = pareto_row()
    for index, fold in enumerate(row.folds):
        hardware = fold.training_manifest.read().value.hardware
        row = _changed_fold_input(
            row,
            "training_manifest",
            index=index,
            hardware=hardware.model_copy(update={"cpu_model": "Unknown CPU"}),
        )
    step, _ = pareto_step(row)
    (result,) = step.run()
    assert result.training_energy_kwh is None
    assert result.training_cost_czk is None
    assert result.inference_cost_czk_per_note == pytest.approx(5.152778e-7)
    assert result.operation_matches_training_notes is None
    assert result.break_even is None
    assert result.break_even_notes is None
    assert [(record.levelname, record.message) for record in caplog.records] == [
        (
            "WARNING",
            (
                "Řádek smoketest: CPU tréninku Unknown CPU není v cost_model.json, "
                "cena tréninku zůstane nezměřená."
            ),
        )
    ]


def test_missing_reference_refuses_write() -> None:
    """Chybějící reference je chyba konfigurace před zápisem."""
    step, sink = pareto_step(pareto_row())
    step = replace(
        step,
        cost_model=FixedInput(
            step.cost_model.read().value.model_copy(update={"reference_row": "missing"})
        ),
    )
    with pytest.raises(InvalidInputError, match="missing"):
        step.run()
    sink.write.assert_not_called()
    fold_write(step).assert_not_called()
    cast("Mock", step.comparison_sink).write.assert_not_called()


def test_median_of_fold_sums() -> None:
    """Tři foldy dají medián součtů 2,06, nikoli součet mediánů 2,02."""
    row = pareto_row()
    row = replace(row, folds=(*row.folds, row.folds[0]))
    evaluation = row.evaluated.manifest.read().value
    row = replace(
        row,
        evaluated=replace(
            row.evaluated,
            manifest=FixedInput(
                evaluation.model_copy(
                    update={
                        "folds": (
                            *evaluation.folds,
                            evaluation.folds[0].model_copy(update={"fold": 2}),
                        )
                    }
                )
            ),
        ),
    )
    row = _changed_fold_input(row, "training_manifest", index=2, fold=2)
    for index, (cpu, gpu) in enumerate(((10, 3), (20, 1), (60, 2))):
        row = _changed_fold_input(
            row, "training_benchmark", index=index, cpu_seconds=cpu
        )
        row = _changed_fold_input(
            row,
            "training_costs",
            index=index,
            gpu=GpuMeasurement(seconds=1, devices=(gpu_usage(gpu * 3.6e6),)),
        )
    step, _ = pareto_step(row)
    assert step.run()[0].training_energy_kwh == pytest.approx(2.06)


def other_row() -> ParetoRow:
    """Připraví dražší trénink a levnější provoz druhého modelu.

    Returns:
        Druhý model se stejnou kohortou, splitem a platným původem.
    """
    row = pareto_row()
    evaluated = row.evaluated
    row = replace(
        row,
        evaluated=replace(
            evaluated,
            manifest=FixedInput(
                evaluated.manifest.read().value.model_copy(
                    update={"row_id": "other", "metrics_sha256": "9" * 64}
                ),
                sha256="8" * 64,
            ),
            metrics_file=FixedArtifact(digest="9" * 64),
            metrics=Mock(
                read=Mock(
                    return_value=tuple(
                        replace(
                            metric,
                            row_id="other",
                            decision=replace(
                                metric.decision, recall=0.5, accuracy=0.75
                            ),
                        )
                        for metric in evaluated.metrics.read()
                    )
                )
            ),
        ),
    )
    for index in range(2):
        row = _changed_fold_input(row, "training_manifest", index=index, row_id="other")
        row = _changed_fold_input(
            row,
            "training_costs",
            index=index,
            gpu=GpuMeasurement(seconds=1, devices=(gpu_usage((3 + index) * 3.6e6),)),
        )
        row = _with_gpu_energy(row, "inference.costs", index, 0.0)
    return row


def test_reference_is_not_first() -> None:
    """Reference se vybírá podle identity, nikoli pořadí matice."""
    step, _ = pareto_step(pareto_row())
    step = replace(step, rows=(other_row(), *step.rows))
    other, reference = step.run()
    assert other.training_energy_kwh == pytest.approx(3.52)
    assert other.training_cost_czk == pytest.approx(24.64)
    assert other.inference_joules_per_note == pytest.approx(0.225)
    assert other.break_even == BreakEven.ROW_PAYS_OFF
    assert other.break_even_notes == pytest.approx(180000000)
    assert other.operation_matches_training_notes == pytest.approx(56320000)
    assert reference.break_even == BreakEven.EQUAL


def test_missing_inference_preserves_training() -> None:
    """Chybějící čítač provozu zachová změřený trénink řádku."""
    row = _with_gpu_energy(pareto_row(), "inference.costs", 1, None)
    step, _ = pareto_step(row)
    (result,) = step.run()
    assert result.training_energy_kwh == pytest.approx(1.52)
    assert result.training_cost_czk == pytest.approx(10.64)
    assert result.inference_cost_czk_per_note is None
    assert result.operation_matches_training_notes is None
    assert result.break_even is None
    assert result.break_even_notes is None


def test_missing_reference_preserves_measured_row() -> None:
    """Nezměřená reference ponechá řádku vlastní ceny a objem provozu."""
    reference = _with_gpu_energy(pareto_row(), "inference.costs", 1, None)
    step, _ = pareto_step(reference)
    step = replace(step, rows=(reference, other_row()))
    _, result = step.run()
    assert result.training_energy_kwh == pytest.approx(3.52)
    assert result.training_cost_czk == pytest.approx(24.64)
    assert result.inference_cost_czk_per_note == pytest.approx(4.375e-7)
    assert result.operation_matches_training_notes == pytest.approx(56320000)
    assert result.break_even is None
    assert result.break_even_notes is None


def test_record_preserves_ablation() -> None:
    """Záznam přenese ablaci společnou všem foldům."""
    row = pareto_row()
    for index in range(len(row.folds)):
        row = _changed_fold_input(
            row, "training_manifest", index=index, ablation=Ablation.STRIP
        )
    step, _ = pareto_step(row)
    assert step.run()[0].ablation is Ablation.STRIP
    cast("Mock", step.comparison_sink).write.assert_called_once_with(())
    assert [fold.ablation for fold in fold_write(step).call_args.args[0]] == [
        Ablation.STRIP,
        Ablation.STRIP,
    ]


RATIOS = (
    "czk_per_avoided_mismatch",
    "czk_per_avoided_false_negative",
    "czk_per_avoided_false_positive",
)


def test_cost_folds_and_mismatches() -> None:
    """Dva foldy a reference odpovídají ručnímu orákulu briefu."""
    step, _ = pareto_step(pareto_row())
    (result,) = step.run()
    assert result.false_negatives_per_note == pytest.approx(0.375)
    assert result.false_positives_per_note == pytest.approx(0.25)
    folds = fold_write(step).call_args.args[0]
    for actual, expected in zip(folds, COST_FOLDS_FIXTURE_ROWS[:2], strict=True):
        for field in (
            "fold",
            "inference_latency_p50_seconds",
            "inference_latency_p95_seconds",
            "inference_joules_per_note",
            "inference_cost_czk_per_note",
            "inference_cost_czk_per_note_min_price",
            "inference_cost_czk_per_note_max_price",
            "inference_notes_per_second",
        ):
            assert getattr(actual, field) == pytest.approx(getattr(expected, field))
        evaluation = evaluation_manifest()
        assert actual.evaluation_manifest_sha256 == "a" * 64
        assert actual.metrics_sha256 == evaluation.metrics_sha256
        assert actual.dataset_sha256 == evaluation.dataset_sha256
        assert actual.split_sha256 == evaluation.split_sha256
        assert actual.cost_model_sha256 == "e" * 64


@pytest.mark.parametrize("unknown_cpu", [None, "other", "smoketest"])
@pytest.mark.parametrize("reverse", [False, True])
def test_incremental_cost_independent_of_training(
    unknown_cpu: str | None, *, reverse: bool
) -> None:
    """Párová cena provozu nezávisí na dostupnosti měření tréninku."""
    rows = [other_row(), pareto_row()]
    for i, row in enumerate(rows):
        if row.evaluated.manifest.read().value.row_id == unknown_cpu:
            hardware = row.folds[0].training_manifest.read().value.hardware
            rows[i] = _changed_fold_input(
                row,
                "training_manifest",
                hardware=hardware.model_copy(update={"cpu_model": "Unknown CPU"}),
            )
    step, _ = pareto_step(rows[0])
    step = replace(
        step,
        rows=tuple(reversed(rows)) if reverse else tuple(rows),
        cost_model=FixedInput(
            step.cost_model.read().value.model_copy(update={"reference_row": "other"})
        ),
    )
    results = step.run()
    assert [
        (fold.row_id, fold.fold) for fold in fold_write(step).call_args.args[0]
    ] == (
        [("smoketest", 0), ("smoketest", 1), ("other", 0), ("other", 1)]
        if reverse
        else [("other", 0), ("other", 1), ("smoketest", 0), ("smoketest", 1)]
    )
    if unknown_cpu:
        assert (
            next(
                result for result in results if result.row_id == "smoketest"
            ).break_even
            is None
        )
    (comparison,) = cast("Mock", step.comparison_sink).write.call_args.args[0]
    baseline, row = (item.evaluated for item in step.rows)
    evaluation = row.manifest.read()
    reference = baseline.manifest.read()
    assert (comparison.row_id, comparison.baseline_row_id) == (
        ("other", "smoketest") if reverse else ("smoketest", "other")
    )
    assert {
        field: getattr(comparison, field)
        for field in (
            "evaluation_manifest_sha256",
            "metrics_sha256",
            "baseline_evaluation_manifest_sha256",
            "baseline_metrics_sha256",
            "dataset_sha256",
            "split_sha256",
            "cost_model_sha256",
        )
    } == {
        "evaluation_manifest_sha256": evaluation.sha256,
        "metrics_sha256": row.metrics_file.sha256(),
        "baseline_evaluation_manifest_sha256": reference.sha256,
        "baseline_metrics_sha256": baseline.metrics_file.sha256(),
        "dataset_sha256": evaluation.value.dataset_sha256,
        "split_sha256": evaluation.value.split_sha256,
        "cost_model_sha256": step.cost_model.read().sha256,
    }
    assert comparison.inference_cost_czk_per_note_difference == pytest.approx(
        -7.777778e-8 if reverse else 7.777778e-8
    )
    assert [getattr(comparison, field) for field in RATIOS] == (
        [None, None, None]
        if reverse
        else pytest.approx([1.244444e-7, 2.074074e-7, 3.111111e-7])
    )


def test_missing_fold_preserves_latency_and_throughput() -> None:
    """Nezměřené GPU smaže jen energii a ceny konkrétního foldu."""
    step, _ = pareto_step(_with_gpu_energy(pareto_row(), "inference.costs", 1, None))
    step.run()
    first, missing = fold_write(step).call_args.args[0]
    assert first.inference_joules_per_note == pytest.approx(0.33125)
    assert missing.inference_latency_p95_seconds == pytest.approx(0.04)
    assert missing.inference_notes_per_second == pytest.approx(166.6667)
    assert missing.inference_joules_per_note is None
    assert all(
        getattr(missing, f.name) is None
        for f in fields(CostFold)
        if f.name.startswith("inference_cost")
    )


def test_incremental_cost_requires_measured_reference() -> None:
    """Reference bez provozu zachová neshody a odstraní všechny poměry."""
    step, _ = pareto_step(_with_gpu_energy(pareto_row(), "inference.costs", 0, None))
    step = replace(step, rows=(*step.rows, other_row()))
    for result in step.run():
        assert result.false_negatives_per_note > 0
    (comparison,) = cast("Mock", step.comparison_sink).write.call_args.args[0]
    assert comparison.inference_cost_czk_per_note_difference is None
    assert all(getattr(comparison, field) is None for field in RATIOS)


def test_empty_metrics_refuse_both_writes() -> None:
    """Prázdné metriky se odmítnou před zápisem obou tabulek."""
    row = pareto_row()
    row = replace(
        row, evaluated=replace(row.evaluated, metrics=Mock(read=Mock(return_value=())))
    )
    step, sink = pareto_step(row)
    with pytest.raises(InvalidInputError):
        step.run()
    sink.write.assert_not_called()
    fold_write(step).assert_not_called()
    cast("Mock", step.comparison_sink).write.assert_not_called()


def cpu_inference(fold: FoldMeasurements) -> InferenceMeasurement:
    """Sestaví měření CPU s hodnotami ručního orákula briefu.

    Returns:
        Náklady a manifest navázané na původní trénink.
    """
    costs = fold.inference.costs.read().value
    costs = costs.model_copy(
        update={
            "device": "cpu",
            "batch": BatchThroughput(notes=1000, seconds=2.0, cpu_package_joules=112.5),
            "latency": Latency(samples=1000, p50_seconds=0.005, p95_seconds=0.008),
            "gpu": costs.gpu.model_copy(
                update={"devices": (gpu_usage(10.0, device=costs.hardware.gpus[0]),)}
            ),
        }
    )
    return InferenceMeasurement(
        FixedInput(costs, source="cpu-costs"),
        FixedInput(fold.inference.manifest.read().value, source="cpu-manifest"),
    )


def test_cpu_inference_adds_cost_folds_only() -> None:
    """Doplňkové CPU má vlastní cenu a zachová hlavní Pareto záznam."""
    row = pareto_row()
    original, _ = pareto_step(row)
    expected = original.run()
    first = replace(row.folds[0], cpu_inference=cpu_inference(row.folds[0]))
    step, _ = pareto_step(replace(row, folds=(first, row.folds[1])))

    assert step.run() == expected
    assert expected[0].inference_joules_per_note == pytest.approx(0.265)
    records = fold_write(step).call_args.args[0]
    assert [(r.row_id, r.fold, r.device) for r in records] == [
        ("smoketest", 0, "cuda"),
        ("smoketest", 0, "cpu"),
        ("smoketest", 1, "cuda"),
    ]
    cpu = records[1]
    assert cpu.inference_joules_per_note == pytest.approx(0.1225)
    assert cpu.inference_cost_czk_per_note == pytest.approx(2.381944e-7)
    assert cpu.inference_cost_czk_per_note_min_price == pytest.approx(1.225e-7)
    assert cpu.inference_cost_czk_per_note_max_price == pytest.approx(3.675e-7)
    assert cpu.inference_notes_per_second == 500


@pytest.mark.parametrize(
    ("main_device", "extra_device"),
    [("cpu", "cpu"), ("cuda", "cuda"), ("cpu", "cuda")],
)
def test_cpu_inference_on_main_device_is_refused(
    main_device: Device, extra_device: Device
) -> None:
    """Doplňkové měření připouští pouze dvojici hlavní CUDA a vedlejší CPU."""
    row = pareto_row()
    for index in range(2):
        row = _changed_fold_input(
            row, "inference.costs", index=index, device=main_device
        )
    first = row.folds[0]
    extra = InferenceMeasurement(
        FixedInput(
            first.inference.costs.read().value.model_copy(
                update={"device": extra_device}
            ),
            source="extra-costs",
        ),
        first.inference.manifest,
    )
    step, sink = pareto_step(
        replace(row, folds=(replace(first, cpu_inference=extra), row.folds[1]))
    )
    with pytest.raises(InvalidInputError, match="extra-costs"):
        step.run()
    sink.write.assert_not_called()
    fold_write(step).assert_not_called()
    cast("Mock", step.comparison_sink).write.assert_not_called()


def test_main_inference_devices_must_match_across_folds() -> None:
    """Medián hlavního měření nesmí sloučit CUDA a CPU různých foldů."""
    row = _changed_fold_input(pareto_row(), "inference.costs", index=1, device="cpu")
    step, sink = pareto_step(row)
    with pytest.raises(InvalidInputError, match="inference-costs-1"):
        step.run()
    sink.write.assert_not_called()
    fold_write(step).assert_not_called()
    cast("Mock", step.comparison_sink).write.assert_not_called()


@pytest.mark.parametrize(
    ("target", "field", "source"),
    [
        ("costs", "training_manifest_sha256", "cpu-costs"),
        ("manifest", "training_manifest_sha256", "cpu-manifest"),
        ("manifest", "decision_rule_sha256", "cpu-manifest"),
    ],
)
def test_cpu_inference_refuses_foreign_lineage(
    target: str, field: str, source: str
) -> None:
    """Cizí trénink či protokol měření CPU odmítne před oběma zápisy."""
    row = pareto_row()
    first = row.folds[0]
    cpu = cpu_inference(first)
    loaded = getattr(cpu, target).read()
    cpu = replace(
        cpu,
        **{
            target: FixedInput(
                loaded.value.model_copy(update={field: "0" * 64}), source=source
            )
        },
    )
    step, sink = pareto_step(
        replace(row, folds=(replace(first, cpu_inference=cpu), row.folds[1]))
    )
    with pytest.raises(InvalidInputError, match=source):
        step.run()
    sink.write.assert_not_called()
    fold_write(step).assert_not_called()
    cast("Mock", step.comparison_sink).write.assert_not_called()


@pytest.mark.parametrize("include_cpu", [True, False])
def test_entrypoint_reads_cpu_inference_of_listed_rows(
    tmp_path: Path, *, include_cpu: bool
) -> None:
    """Jen vyjmenované řádky přidají měření CPU; Pareto zůstane jediný."""
    paths = write_pareto_inputs(tmp_path)
    for k, fold in enumerate(pareto_row().folds):
        cpu = cpu_inference(fold)
        root = paths.experiment / f"smoketest/fold-{k}"
        costs = load_inference_costs(root / "inference_costs.json")
        write_model(
            root / "inference_costs_cpu.json",
            cpu.costs.read().value.model_copy(
                update={"training_manifest_sha256": costs.training_manifest_sha256}
            ),
        )
        write_model(
            root / "inference_manifest_cpu.json",
            load_inference_manifest(root / "inference_manifest.json"),
        )
    paths = replace(
        paths, cpu_rows=frozenset({"smoketest"}) if include_cpu else frozenset()
    )
    assert run(paths=paths) is ExitCode.OK
    assert pq.read_table(paths.output).num_rows == 1
    folds = pq.read_table(paths.cost_folds).to_pylist()
    assert [(f["fold"], f["device"]) for f in folds] == (
        [(0, "cuda"), (0, "cpu"), (1, "cuda"), (1, "cpu")]
        if include_cpu
        else [(0, "cuda"), (1, "cuda")]
    )
    if include_cpu:
        assert [
            f["inference_joules_per_note"] for f in folds if f["device"] == "cpu"
        ] == pytest.approx([0.1225, 0.1225])
    (paths.experiment / "smoketest/fold-0/inference_costs_cpu.json").unlink()
    refused = replace(
        paths,
        cpu_rows=frozenset({"smoketest"}),
        output=tmp_path / "refused.parquet",
        cost_folds=tmp_path / "refused-folds.parquet",
        cost_comparisons=tmp_path / "refused-comparisons.parquet",
    )
    assert run(paths=refused) is ExitCode.REFUSED
    assert not refused.output.exists()
    assert not refused.cost_folds.exists()
    assert not refused.cost_comparisons.exists()


@pytest.mark.parametrize(
    ("package", "expected", "expected_price"),
    [(300.0, 35.0, 35 / 3.6e6 * 7.0), (None, None, None)],
)
def test_package_energy_per_note(
    package: float | None, expected: float | None, expected_price: float | None
) -> None:
    """Dávka deseti zpráv s 300 J z CPU a 50 J z GPU stojí 35 J na zprávu.

    Při chybějícím čítači pouzdra zůstávají energie i cena nezměřené.
    """
    row = pareto_row()
    for index in range(len(row.folds)):
        row = _changed_fold_input(
            row,
            "inference.costs",
            index=index,
            batch=BatchThroughput(notes=10, seconds=4.0, cpu_package_joules=package),
        )
        row = _with_gpu_energy(row, "inference.costs", index, 50.0)
    step, _ = pareto_step(row)
    (result,) = step.run()
    assert result.inference_joules_per_note == pytest.approx(expected)
    assert result.inference_cost_czk_per_note == pytest.approx(expected_price)
