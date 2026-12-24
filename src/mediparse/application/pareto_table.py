"""Složení kvality a měření řádků po ověření úplného řetězu původu."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from mediparse.application.run_table import EvaluatedRow, VerifiedRow, verified_rows
from mediparse.domain.evaluation import macro_f1
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.measurement import (
    JOULES_PER_KWH,
    cold_start_seconds,
    describe_machines,
    gpu_energy_joules,
    gpu_energy_kwh,
    gpu_hours,
    gpu_memory_added_bytes,
    gpu_memory_with_model_bytes,
    joules_to_kwh,
    throughput,
)
from mediparse.domain.measurement_protocol import MeasurementProtocol
from mediparse.domain.mismatches import count_mismatches
from mediparse.domain.pareto import CostComparison, CostFold, ParetoRecord, fold_median
from mediparse.domain.quality import compared_pairs
from mediparse.domain.run_manifest import ensure_lineage, ensure_row_folds
from mediparse.domain.total_cost import EnergyCost, czk_per_avoided

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from mediparse.application.ports.provenance import LoadedInput
    from mediparse.domain.costs import InferenceCosts, TrainingCosts
    from mediparse.domain.digest import Loaded
    from mediparse.domain.evaluation import DiagnosisMetrics
    from mediparse.domain.identity import Fold, RowId
    from mediparse.domain.measurement import StepBenchmark
    from mediparse.domain.run_manifest import (
        InferenceManifest,
        RunManifest,
        StageRefinementManifest,
        StageTuningManifest,
    )
    from mediparse.domain.total_cost import CostModel

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class InferenceMeasurement:
    """Náklady a manifest jednoho měření inference."""

    costs: LoadedInput[InferenceCosts]
    manifest: LoadedInput[InferenceManifest]


@dataclass(frozen=True)
class FoldMeasurements:
    """Manifesty, náklady a benchmarky jednoho foldu."""

    training_manifest: LoadedInput[RunManifest]
    training_costs: LoadedInput[TrainingCosts]
    training_benchmark: LoadedInput[StepBenchmark]
    inference: InferenceMeasurement
    inference_benchmark: LoadedInput[StepBenchmark]
    cpu_inference: InferenceMeasurement | None


@dataclass(frozen=True)
class ParetoRow:
    """Evaluace řádku, měření jeho foldů a obě fáze ladění."""

    evaluated: EvaluatedRow
    folds: Sequence[FoldMeasurements]
    refinement: LoadedInput[StageRefinementManifest]
    screening: LoadedInput[StageTuningManifest]


@dataclass(frozen=True)
class _RowMeasurements:
    """Ověřená měření a ladění řádku připravená k agregaci."""

    verified: VerifiedRow
    trainings: tuple[RunManifest, ...]
    training_costs: tuple[TrainingCosts, ...]
    training_benchmarks: tuple[StepBenchmark, ...]
    inference_costs: tuple[InferenceCosts, ...]
    cpu_inference_costs: tuple[InferenceCosts | None, ...]
    inference_benchmarks: tuple[StepBenchmark, ...]
    refinement: StageRefinementManifest
    screening: StageTuningManifest

    @property
    def row_id(self) -> RowId:
        """Vrátí identitu řádku ověřené evaluace.

        Returns:
            Identita řádku matice.
        """
        return self.verified.manifest.value.row_id

    @property
    def metrics(self) -> tuple[DiagnosisMetrics, ...]:
        """Vrátí metriky diagnóz ověřeného řádku.

        Returns:
            Metriky ve stejném pořadí jako záznamy evaluace.
        """
        return tuple(record.metrics for record in self.verified.records)


class ParetoSink(Protocol):
    """Zapisovač veřejných záznamů kvality a nákladů."""

    def write(self, records: Sequence[ParetoRecord]) -> None:
        """Zapíše záznamy v pořadí vstupů."""


class CostFoldSink(Protocol):
    """Zapisovač veřejných provozních měření foldů."""

    def write(self, records: Sequence[CostFold]) -> None:
        """Zapíše záznamy v pořadí řádků a foldů."""


class CostComparisonSink(Protocol):
    """Zapisovač veřejných cen všech dvojic hlavních modelů."""

    def write(self, records: Sequence[CostComparison]) -> None:
        """Zapíše dvojice v pořadí matice."""


@dataclass(frozen=True)
class ParetoTable:
    """Ověření původu a agregace měření všech foldů řádků."""

    rows: Sequence[ParetoRow]
    protocol: LoadedInput[MeasurementProtocol]
    cost_model: LoadedInput[CostModel]
    sink: ParetoSink
    fold_sink: CostFoldSink
    comparison_sink: CostComparisonSink

    def run(self) -> tuple[ParetoRecord, ...]:
        """Ověří vstupy a zapíše jeden záznam na řádek matice.

        Returns:
            Zapsané záznamy v pořadí matice.

        Raises:
            InvalidInputError: V matici chybí referenční řádek.
        """
        evaluated = verified_rows(tuple(row.evaluated for row in self.rows))
        protocol = self.protocol.read()
        cost_model = self.cost_model.read()
        measurements = tuple(
            _verified_folds(row, verified, protocol)
            for row, verified in zip(self.rows, evaluated, strict=True)
        )
        energies = {row.row_id: _row_energy(row, cost_model) for row in measurements}
        reference_id = cost_model.value.reference_row
        if reference_id not in energies:
            msg = f"Referenční řádek {reference_id} není v matici."
            raise InvalidInputError(msg)
        records = tuple(
            _record(
                row,
                protocol.value,
                cost_model=cost_model,
                energy=energies[row.row_id],
                reference=energies[reference_id],
            )
            for row in measurements
        )
        folds = []
        for row in measurements:
            for training, main, cpu in zip(
                row.trainings, row.inference_costs, row.cpu_inference_costs, strict=True
            ):
                folds.extend(
                    _cost_fold(row, training.fold, costs, cost_model)
                    for costs in (main, cpu)
                    if costs is not None
                )
        comparisons = _cost_comparisons(measurements, energies, cost_model)
        self.sink.write(records)
        self.fold_sink.write(folds)
        self.comparison_sink.write(comparisons)
        logger.info("Zapsána tabulka kvality a nákladů: %d řádků.", len(records))
        return records


def _verified_folds(
    row: ParetoRow, verified: VerifiedRow, protocol: Loaded[MeasurementProtocol]
) -> _RowMeasurements:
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
    cpu_inference_costs = []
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
        training_cost = fold.training_costs.read()
        ensure_lineage(
            training_cost.value,
            {"training_manifest_sha256": training.sha256},
            subject=training_cost.source,
        )
        inference = _verified_inference(
            fold.inference,
            training,
            protocol,
        )
        if inference_costs and inference.value.device != inference_costs[0].device:
            msg = f"{inference.source}: Hlavní měření foldů řádku musí mít stejné zařízení."
            raise InvalidInputError(msg)
        cpu = None
        if fold.cpu_inference is not None:
            cpu = _verified_inference(fold.cpu_inference, training, protocol)
            if (inference.value.device, cpu.value.device) != ("cuda", "cpu"):
                msg = f"{cpu.source}: Doplňkové měření vyžaduje hlavní CUDA a doplňkové CPU."
                raise InvalidInputError(msg)
        training_costs.append(training_cost.value)
        inference_costs.append(inference.value)
        cpu_inference_costs.append(None if cpu is None else cpu.value)
    return _RowMeasurements(
        verified,
        tuple(training.value for training in trainings),
        tuple(training_costs),
        tuple(fold.training_benchmark.read().value for fold in row.folds),
        tuple(inference_costs),
        tuple(cpu_inference_costs),
        tuple(fold.inference_benchmark.read().value for fold in row.folds),
        refinement.value,
        screening.value,
    )


def _verified_inference(
    measurement: InferenceMeasurement,
    training: Loaded[RunManifest],
    protocol: Loaded[MeasurementProtocol],
) -> Loaded[InferenceCosts]:
    costs = measurement.costs.read()
    manifest = measurement.manifest.read()
    for loaded in (costs, manifest):
        ensure_lineage(
            loaded.value,
            {"training_manifest_sha256": training.sha256},
            subject=loaded.source,
        )
    ensure_lineage(
        manifest.value,
        # Otisk protokolu měření; přejmenování pole by změnilo otisk kódu tréninku a vynutilo přetrénování.
        {"decision_rule_sha256": protocol.sha256},
        subject=manifest.source,
    )
    return costs


def _inference_joules_per_note(costs: InferenceCosts) -> float | None:
    joules = gpu_energy_joules(costs.gpu)
    return (
        None
        if joules is None or costs.batch.cpu_package_joules is None
        else MeasurementProtocol.inference_energy_joules(
            costs.batch.cpu_package_joules, joules
        )
        / costs.batch.notes
    )


@dataclass(frozen=True)
class _RowEnergy:
    """Samostatně dostupné mediány tréninku a provozu."""

    training_kwh: float | None
    inference_joules: float | None

    def complete(self) -> EnergyCost | None:
        """Složí cenu, jen pokud jsou změřeny obě složky.

        Returns:
            Úplná cena nebo nezměřeno.
        """
        if self.training_kwh is None or self.inference_joules is None:
            return None
        return EnergyCost(self.training_kwh, self.inference_joules)


def _row_energy(row: _RowMeasurements, model: Loaded[CostModel]) -> _RowEnergy:
    unknown_cpus = {
        training.hardware.cpu_model for training in row.trainings
    } - model.value.cpu_watts_per_core.keys()
    for cpu in sorted(unknown_cpus):
        logger.warning(
            "Řádek %s: CPU tréninku %s není v %s, cena tréninku zůstane nezměřená.",
            row.row_id,
            cpu,
            model.source,
        )
    return _RowEnergy(
        fold_median([
            model.value.training_energy_kwh(
                training.hardware.cpu_model,
                benchmark.cpu_seconds,
                gpu_energy_kwh(costs.gpu),
            )
            for training, benchmark, costs in zip(
                row.trainings, row.training_benchmarks, row.training_costs, strict=True
            )
        ]),
        fold_median([
            _inference_joules_per_note(costs) for costs in row.inference_costs
        ]),
    )


def _record(
    row: _RowMeasurements,
    protocol: MeasurementProtocol,
    *,
    cost_model: Loaded[CostModel],
    energy: _RowEnergy,
    reference: _RowEnergy,
) -> ParetoRecord:
    verified = row.verified
    evaluation = verified.manifest.value
    complete = energy.complete()
    reference_complete = reference.complete()
    break_even, notes = (
        complete.break_even(reference_complete)
        if complete is not None and reference_complete is not None
        else (None, None)
    )
    training_energies = [gpu_energy_kwh(costs.gpu) for costs in row.training_costs]
    mismatches = count_mismatches(row.metrics)
    return ParetoRecord(
        row_id=evaluation.row_id,
        stage=row.trainings[0].stage,
        ablation=row.trainings[0].ablation,
        folds=len(row.trainings),
        macro_f1=macro_f1(row.metrics),
        evaluation_manifest_sha256=verified.manifest.sha256,
        metrics_sha256=evaluation.metrics_sha256,
        dataset_sha256=evaluation.dataset_sha256,
        split_sha256=evaluation.split_sha256,
        inference_latency_p50_seconds=fold_median([
            costs.latency.p50_seconds for costs in row.inference_costs
        ]),
        inference_latency_p95_seconds=fold_median([
            costs.latency.p95_seconds for costs in row.inference_costs
        ]),
        inference_notes_per_second=fold_median([
            throughput(costs.batch) for costs in row.inference_costs
        ]),
        inference_joules_per_note=energy.inference_joules,
        # Celý krok zahrnuje i ověření souladu; RAM inference je horní mez.
        inference_max_rss_mb=fold_median([
            benchmark.max_rss_mb for benchmark in row.inference_benchmarks
        ]),
        inference_gpu_memory_with_model_bytes=fold_median([
            gpu_memory_with_model_bytes(costs) for costs in row.inference_costs
        ]),
        inference_model_bytes=fold_median([
            costs.size.file_bytes for costs in row.inference_costs
        ]),
        inference_parameters=fold_median([
            costs.size.parameters for costs in row.inference_costs
        ]),
        inference_cold_start_seconds=fold_median([
            cold_start_seconds(costs.cold_start) for costs in row.inference_costs
        ]),
        inference_machines=describe_machines([
            costs.hardware for costs in row.inference_costs
        ]),
        inference_reference_machine=all(
            protocol.is_reference_machine(costs.hardware)
            for costs in row.inference_costs
        ),
        training_seconds=fold_median([
            benchmark.seconds for benchmark in row.training_benchmarks
        ]),
        training_cpu_seconds=fold_median([
            benchmark.cpu_seconds for benchmark in row.training_benchmarks
        ]),
        training_max_rss_mb=fold_median([
            benchmark.max_rss_mb for benchmark in row.training_benchmarks
        ]),
        training_gpu_hours=fold_median([
            gpu_hours(costs.gpu) for costs in row.training_costs
        ]),
        training_gpu_energy_kwh=fold_median(training_energies),
        training_gpu_memory_added_bytes=fold_median([
            gpu_memory_added_bytes(costs.gpu) for costs in row.training_costs
        ]),
        training_machines=describe_machines([
            training.hardware for training in row.trainings
        ]),
        training_energy_kwh=energy.training_kwh,
        training_cost_czk=cost_model.value.cost_czk(energy.training_kwh),
        training_kg_co2=cost_model.value.co2_kg(energy.training_kwh),
        inference_cost_czk_per_note=cost_model.value.cost_czk(
            joules_to_kwh(energy.inference_joules)
        ),
        inference_kg_co2_per_note=cost_model.value.co2_kg(
            joules_to_kwh(energy.inference_joules)
        ),
        false_negatives_per_note=mismatches.false_negatives_per_note,
        false_positives_per_note=mismatches.false_positives_per_note,
        operation_matches_training_notes=(
            None if complete is None else complete.operation_matches_training_notes()
        ),
        break_even=break_even,
        break_even_notes=notes,
        cost_model_sha256=cost_model.sha256,
        tuning_trials=row.screening.completed_trials + row.refinement.completed_trials,
        # Součet časů pokusů, při souběhu nejde o čas na hodinách.
        tuning_seconds=row.screening.seconds + row.refinement.seconds,
        tuning_machines=describe_machines([
            row.screening.hardware,
            row.refinement.hardware,
        ]),
    )


def _cost_fold(
    row: _RowMeasurements,
    fold: Fold,
    costs: InferenceCosts,
    model: Loaded[CostModel],
) -> CostFold:
    evaluation = row.verified.manifest.value
    joules = _inference_joules_per_note(costs)
    kwh = joules_to_kwh(joules)
    min_price, max_price = model.value.cost_range_czk(kwh)
    return CostFold(
        row_id=row.row_id,
        ablation=row.trainings[0].ablation,
        fold=fold,
        device=costs.device,
        evaluation_manifest_sha256=row.verified.manifest.sha256,
        metrics_sha256=evaluation.metrics_sha256,
        dataset_sha256=evaluation.dataset_sha256,
        split_sha256=evaluation.split_sha256,
        inference_latency_p50_seconds=costs.latency.p50_seconds,
        inference_latency_p95_seconds=costs.latency.p95_seconds,
        inference_notes_per_second=throughput(costs.batch),
        inference_joules_per_note=joules,
        inference_cost_czk_per_note=model.value.cost_czk(kwh),
        inference_cost_czk_per_note_min_price=min_price,
        inference_cost_czk_per_note_max_price=max_price,
        cost_model_sha256=model.sha256,
    )


def _cost_comparisons(
    rows: Sequence[_RowMeasurements],
    energies: Mapping[RowId, _RowEnergy],
    model: Loaded[CostModel],
) -> tuple[CostComparison, ...]:
    main = {row.row_id: row for row in rows if row.trainings[0].ablation is None}
    records = []
    for baseline_id, row_id in compared_pairs(tuple(main)):
        row = main[row_id].verified
        baseline = main[baseline_id].verified
        energy = energies[row_id].inference_joules
        baseline_energy = energies[baseline_id].inference_joules
        difference = (
            None
            if energy is None or baseline_energy is None
            else model.value.cost_czk((energy - baseline_energy) / JOULES_PER_KWH)
        )
        current = count_mismatches(main[row_id].metrics)
        reference = count_mismatches(main[baseline_id].metrics)
        per_mismatch, per_false_negative, per_false_positive = (
            None if difference is None else czk_per_avoided(difference, avoided)
            for avoided in (
                reference.total_per_note - current.total_per_note,
                reference.false_negatives_per_note - current.false_negatives_per_note,
                reference.false_positives_per_note - current.false_positives_per_note,
            )
        )
        evaluation = row.manifest.value
        records.append(
            CostComparison(
                row_id=row_id,
                baseline_row_id=baseline_id,
                inference_cost_czk_per_note_difference=difference,
                czk_per_avoided_mismatch=per_mismatch,
                czk_per_avoided_false_negative=per_false_negative,
                czk_per_avoided_false_positive=per_false_positive,
                evaluation_manifest_sha256=row.manifest.sha256,
                metrics_sha256=evaluation.metrics_sha256,
                baseline_evaluation_manifest_sha256=baseline.manifest.sha256,
                baseline_metrics_sha256=baseline.manifest.value.metrics_sha256,
                dataset_sha256=evaluation.dataset_sha256,
                split_sha256=evaluation.split_sha256,
                cost_model_sha256=model.sha256,
            )
        )
    return tuple(records)
