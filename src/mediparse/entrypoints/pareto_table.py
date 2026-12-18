"""Složení tabulky kvality a nákladů ze zveřejněných agregátů."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from mediparse.application.pareto_table import FoldMeasurements, ParetoRow, ParetoTable
from mediparse.application.run_table import EvaluatedRow
from mediparse.entrypoints.cli import configure_logging, refusing_invalid_input
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.entrypoints.stage_paths import (
    refinement_manifest_path,
    screening_manifest_path,
)
from mediparse.infrastructure.decision_rule_file import load_decision_rule
from mediparse.infrastructure.file_digest import FileArtifact, LoadedFile
from mediparse.infrastructure.measurement_files import (
    load_inference_costs,
    load_inference_manifest,
    load_step_benchmark,
    load_training_costs,
)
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
    from pathlib import Path

    from mediparse.domain.identity import Fold, RowId, StageName


@dataclass(frozen=True, kw_only=True)
class ParetoTablePaths:
    """Kořeny výsledků, matice, foldy, pravidlo a výstup tabulky."""

    experiment: Path
    results: Path
    rows: Mapping[RowId, StageName]
    folds: tuple[Fold, ...]
    rule: Path
    output: Path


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
        root = paths.experiment / row_id
        metrics = root / "metrics.parquet"
        rows.append(
            ParetoRow(
                EvaluatedRow(
                    LoadedFile(
                        root / "evaluation_manifest.json", load_evaluation_manifest
                    ),
                    ParquetMetricsTable(metrics),
                    FileArtifact(metrics),
                ),
                tuple(_fold_measurements(root / f"fold-{k}") for k in paths.folds),
                LoadedFile(
                    refinement_manifest_path(stage, paths.results),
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
        LoadedFile(paths.rule, load_decision_rule),
        ParquetParetoTable(paths.output),
    ).run()
    return ExitCode.OK


def _fold_measurements(root: Path) -> FoldMeasurements:
    return FoldMeasurements(
        LoadedFile(root / "run_manifest.json", load_run_manifest),
        LoadedFile(root / "training_costs.json", load_training_costs),
        LoadedFile(root / "benchmarks/train_model.tsv", load_step_benchmark),
        LoadedFile(root / "inference_costs.json", load_inference_costs),
        LoadedFile(root / "inference_manifest.json", load_inference_manifest),
        LoadedFile(root / "benchmarks/infer_model.tsv", load_step_benchmark),
    )
