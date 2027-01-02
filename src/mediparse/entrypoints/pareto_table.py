"""Složení tabulky kvality a nákladů ze zveřejněných agregátů."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Self

from mediparse.application.pareto_table import (
    FoldMeasurements,
    InferenceMeasurement,
    ParetoRow,
    ParetoTable,
)
from mediparse.application.run_table import EvaluatedRow
from mediparse.entrypoints.cli import configure_logging, refusing_invalid_input
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.entrypoints.stage_paths import (
    experiment_row_paths,
    screening_manifest_path,
)
from mediparse.infrastructure.cost_comparisons import ParquetCostComparisons
from mediparse.infrastructure.cost_folds import ParquetCostFolds
from mediparse.infrastructure.cost_model_file import load_cost_model
from mediparse.infrastructure.file_digest import FileArtifact, LoadedFile
from mediparse.infrastructure.measurement_files import (
    load_inference_costs,
    load_inference_manifest,
    load_step_benchmark,
    load_training_costs,
)
from mediparse.infrastructure.measurement_protocol_file import load_measurement_protocol
from mediparse.infrastructure.metrics_table import ParquetMetricsTable
from mediparse.infrastructure.pareto_table import ParquetParetoTable
from mediparse.infrastructure.run_manifest_file import (
    load_evaluation_manifest,
    load_run_manifest,
    load_stage_refinement_manifest,
    load_stage_tuning_manifest,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mediparse.domain.identity import Fold, RowId, StageName


@dataclass(frozen=True, kw_only=True)
class ParetoTablePaths:
    """Kořeny výsledků, matice, foldy, model ceny, protokol a výstup tabulky."""

    experiment: Path
    results: Path
    refinements: Mapping[RowId, Path]
    rows: Mapping[RowId, StageName]
    cpu_rows: frozenset[RowId]
    folds: tuple[Fold, ...]
    cost_model: Path
    protocol: Path
    output: Path
    cost_folds: Path
    cost_comparisons: Path

    @classmethod
    def of(  # ruff: ignore[too-many-arguments]
        cls,
        inputs: Mapping[str, str],
        outputs: Mapping[str, str],
        *,
        rows: Mapping[RowId, StageName],
        refinements: Mapping[RowId, Path],
        cpu_rows: frozenset[RowId],
        folds: tuple[Fold, ...],
    ) -> Self:
        """Složí souborové cesty předané pravidlem workflow.

        Returns:
            Cesty vstupů a výstupů tabulky.
        """
        return cls(
            experiment=Path(outputs["pareto"]).parent,
            results=Path("results"),
            rows=rows,
            refinements=refinements,
            cpu_rows=cpu_rows,
            folds=folds,
            cost_model=Path(inputs["cost_model"]),
            protocol=Path(inputs["protocol"]),
            output=Path(outputs["pareto"]),
            cost_folds=Path(outputs["cost_folds"]),
            cost_comparisons=Path(outputs["cost_comparisons"]),
        )


def main(*, paths: ParetoTablePaths, log: Path) -> ExitCode:
    """Nastaví logování a složí tabulku.

    Returns:
        Návratový kód kroku.
    """
    configure_logging(log)
    return run(paths=paths)


@refusing_invalid_input
def run(*, paths: ParetoTablePaths) -> ExitCode:
    """Ověří původ nákladů a zapíše veřejné srovnání řádků.

    Returns:
        OK po zápisu, REFUSED pro neplatné nebo nečitelné vstupy.
    """
    rows = []
    for row_id, stage in paths.rows.items():
        row_paths = experiment_row_paths(paths.experiment, row_id, 0)
        metrics = row_paths["metrics"]
        rows.append(
            ParetoRow(
                EvaluatedRow(
                    LoadedFile(
                        row_paths["evaluation_manifest"], load_evaluation_manifest
                    ),
                    ParquetMetricsTable(metrics),
                    FileArtifact(metrics),
                ),
                tuple(
                    _fold_measurements(
                        experiment_row_paths(paths.experiment, row_id, fold),
                        cpu=row_id in paths.cpu_rows,
                    )
                    for fold in paths.folds
                ),
                LoadedFile(
                    paths.refinements[row_id],
                    load_stage_refinement_manifest,
                ),
                LoadedFile(
                    screening_manifest_path(stage, paths.results),
                    load_stage_tuning_manifest,
                ),
            )
        )
    ParetoTable(
        tuple(rows),
        LoadedFile(paths.protocol, load_measurement_protocol),
        LoadedFile(paths.cost_model, load_cost_model),
        ParquetParetoTable(paths.output),
        ParquetCostFolds(paths.cost_folds),
        ParquetCostComparisons(paths.cost_comparisons),
    ).run()
    return ExitCode.OK


def _fold_measurements(paths: Mapping[str, Path], *, cpu: bool) -> FoldMeasurements:
    return FoldMeasurements(
        LoadedFile(paths["training_manifest"], load_run_manifest),
        LoadedFile(paths["training_costs"], load_training_costs),
        LoadedFile(paths["training_benchmark"], load_step_benchmark),
        InferenceMeasurement(
            LoadedFile(paths["inference_costs"], load_inference_costs),
            LoadedFile(paths["inference_manifest"], load_inference_manifest),
        ),
        LoadedFile(paths["inference_benchmark"], load_step_benchmark),
        InferenceMeasurement(
            LoadedFile(paths["cpu_inference_costs"], load_inference_costs),
            LoadedFile(paths["cpu_inference_manifest"], load_inference_manifest),
        )
        if cpu
        else None,
    )
