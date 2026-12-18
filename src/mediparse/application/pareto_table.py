"""Složení kvality a měření řádků po ověření úplného řetězu původu."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from mediparse.application.run_table import EvaluatedRow, VerifiedRow, verified_rows
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.measurement import (
    gpu_energy_joules,
    gpu_hours,
    gpu_memory_added_bytes,
    throughput,
)
from mediparse.domain.pareto import (
    ParetoRecord,
    describe_machines,
    fold_median,
    macro_f1,
)
from mediparse.domain.run_manifest import ensure_lineage, ensure_row_folds

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mediparse.application.ports.provenance import LoadedInput
    from mediparse.domain.costs import InferenceCosts, TrainingCosts
    from mediparse.domain.decision_rule import DecisionRule
    from mediparse.domain.digest import Loaded
    from mediparse.domain.measurement import StepBenchmark
    from mediparse.domain.run_manifest import (
        InferenceManifest,
        RunManifest,
        StageRefinementManifest,
        StageTuningManifest,
    )

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FoldMeasurements:
    """Manifesty, náklady a benchmarky jednoho foldu."""

    training_manifest: LoadedInput[RunManifest]
    training_costs: LoadedInput[TrainingCosts]
    training_benchmark: LoadedInput[StepBenchmark]
    inference_costs: LoadedInput[InferenceCosts]
    inference_manifest: LoadedInput[InferenceManifest]
    inference_benchmark: LoadedInput[StepBenchmark]


@dataclass(frozen=True)
class ParetoRow:
    """Evaluace řádku, měření jeho foldů a obě fáze ladění."""

    evaluated: EvaluatedRow
    folds: Sequence[FoldMeasurements]
    refinement: LoadedInput[StageRefinementManifest]
    screening: LoadedInput[StageTuningManifest]


class ParetoSink(Protocol):
    """Zapisovač veřejných záznamů kvality a nákladů."""

    def write(self, records: Sequence[ParetoRecord]) -> None:
        """Zapíše záznamy v pořadí vstupů."""


@dataclass(frozen=True)
class ParetoTable:
    """Ověření původu a agregace měření všech foldů řádků."""

    rows: Sequence[ParetoRow]
    rule: LoadedInput[DecisionRule]
    sink: ParetoSink

    def run(self) -> tuple[ParetoRecord, ...]:
        """Ověří vstupy a zapíše jeden záznam na řádek matice.

        Returns:
            Zapsané záznamy v pořadí matice.
        """
        evaluated = verified_rows(tuple(row.evaluated for row in self.rows))
        rule = self.rule.read()
        records = tuple(
            _record(row, verified, rule)
            for row, verified in zip(self.rows, evaluated, strict=True)
        )
        self.sink.write(records)
        logger.info("Zapsána tabulka kvality a nákladů: %d řádků.", len(records))
        return records


def _record(
    row: ParetoRow, verified: VerifiedRow, rule: Loaded[DecisionRule]
) -> ParetoRecord:
    evaluation = verified.manifest.value
    trainings = tuple(fold.training_manifest.read() for fold in row.folds)
    try:
        ensure_row_folds(
            tuple(training.value for training in trainings), len(evaluation.folds)
        )
    except InvalidInputError as error:
        msg = f"{verified.manifest.source}: {error}"
        raise InvalidInputError(msg) from error
    refinement = row.refinement.read()
    screening = row.screening.read()
    ensure_lineage(
        refinement.value,
        {"stage_manifest_sha256": screening.sha256},
        subject=refinement.source,
    )
    training_costs = []
    inference_costs = []
    for fold, training, evaluated in zip(
        row.folds, trainings, evaluation.folds, strict=True
    ):
        ensure_lineage(
            training.value,
            {"row_id": evaluation.row_id, "refinement_sha256": refinement.sha256},
            subject=training.source,
        )
        ensure_lineage(
            evaluated,
            {"training_manifest_sha256": training.sha256},
            subject=verified.manifest.source,
        )
        costs = fold.training_costs.read()
        inference = fold.inference_costs.read()
        manifest = fold.inference_manifest.read()
        for loaded in (costs, inference, manifest):
            ensure_lineage(
                loaded.value,
                {"training_manifest_sha256": training.sha256},
                subject=loaded.source,
            )
        ensure_lineage(
            manifest.value,
            {"decision_rule_sha256": rule.sha256},
            subject=manifest.source,
        )
        training_costs.append(costs.value)
        inference_costs.append(inference.value)
    train_benchmarks = [fold.training_benchmark.read().value for fold in row.folds]
    infer_benchmarks = [fold.inference_benchmark.read().value for fold in row.folds]
    energies = []
    training_energies = []
    for inference, training in zip(inference_costs, training_costs, strict=True):
        joules = gpu_energy_joules(inference.gpu)
        energies.append(
            None
            if joules is None
            else rule.value.inference_energy_joules(inference.batch.cpu_seconds, joules)
            / inference.batch.notes
        )
        joules = gpu_energy_joules(training.gpu)
        training_energies.append(None if joules is None else joules / 3.6e6)
    return ParetoRecord(
        row_id=evaluation.row_id,
        stage=trainings[0].value.stage,
        folds=len(trainings),
        macro_f1=macro_f1(tuple(record.metrics for record in verified.records)),
        evaluation_manifest_sha256=verified.manifest.sha256,
        metrics_sha256=evaluation.metrics_sha256,
        dataset_sha256=evaluation.dataset_sha256,
        split_sha256=evaluation.split_sha256,
        inference_latency_p50_seconds=fold_median([
            costs.latency.p50_seconds for costs in inference_costs
        ]),
        inference_latency_p95_seconds=fold_median([
            costs.latency.p95_seconds for costs in inference_costs
        ]),
        inference_notes_per_second=fold_median([
            throughput(costs.batch) for costs in inference_costs
        ]),
        inference_joules_per_note=fold_median(energies),
        # Celý krok zahrnuje i ověření souladu; RAM inference je horní mez.
        inference_max_rss_mb=fold_median([
            benchmark.max_rss_mb for benchmark in infer_benchmarks
        ]),
        inference_gpu_memory_added_bytes=fold_median([
            gpu_memory_added_bytes(costs.gpu) for costs in inference_costs
        ]),
        inference_machines=describe_machines([
            costs.hardware for costs in inference_costs
        ]),
        inference_reference_machine=all(
            rule.value.is_reference_machine(costs.hardware) for costs in inference_costs
        ),
        training_seconds=fold_median([
            benchmark.seconds for benchmark in train_benchmarks
        ]),
        training_cpu_seconds=fold_median([
            benchmark.cpu_seconds for benchmark in train_benchmarks
        ]),
        training_max_rss_mb=fold_median([
            benchmark.max_rss_mb for benchmark in train_benchmarks
        ]),
        training_gpu_hours=fold_median([
            gpu_hours(costs.gpu) for costs in training_costs
        ]),
        training_gpu_energy_kwh=fold_median(training_energies),
        training_gpu_memory_added_bytes=fold_median([
            gpu_memory_added_bytes(costs.gpu) for costs in training_costs
        ]),
        training_machines=describe_machines([
            training.value.hardware for training in trainings
        ]),
        tuning_trials=screening.value.completed_trials
        + refinement.value.completed_trials,
        # Součet časů pokusů, při souběhu nejde o čas na hodinách.
        tuning_seconds=screening.value.seconds + refinement.value.seconds,
        tuning_machines=describe_machines([
            screening.value.hardware,
            refinement.value.hardware,
        ]),
    )
