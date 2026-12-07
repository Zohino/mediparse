"""Vstupní bod složení tabulky běhů z veřejných agregátů."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from mediparse.application.run_table import EvaluatedRow, RunTable
from mediparse.entrypoints.cli import configure_logging, refusing_invalid_input
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.infrastructure.file_digest import FileArtifact, LoadedFile
from mediparse.infrastructure.metrics_table import ParquetMetricsTable, ParquetRunTable
from mediparse.infrastructure.run_manifest_file import load_evaluation_manifest

if TYPE_CHECKING:
    from pathlib import Path


@dataclass(frozen=True, kw_only=True)
class RunTablePaths:
    """Metriky, manifesty a výstup tabulky běhů."""

    metrics: tuple[Path, ...]
    evaluations: tuple[Path, ...]
    output: Path


def main(*, paths: RunTablePaths, log: Path) -> ExitCode:
    """Nastaví logování a složí tabulku.

    Returns:
        Návratový kód kroku.
    """
    configure_logging(log)
    return run(paths=paths)


@refusing_invalid_input
def run(*, paths: RunTablePaths) -> ExitCode:
    """Složí tabulku běhů ze zveřejněných agregátů a manifestů.

    Returns:
        OK po zápisu, REFUSED pro neplatné nebo nečitelné vstupy.
    """
    RunTable(
        tuple(
            EvaluatedRow(
                LoadedFile(evaluation, load_evaluation_manifest),
                ParquetMetricsTable(metrics),
                FileArtifact(metrics),
            )
            for metrics, evaluation in zip(
                paths.metrics, paths.evaluations, strict=True
            )
        ),
        ParquetRunTable(paths.output),
    ).run()
    return ExitCode.OK
