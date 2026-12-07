"""Vstupní bod složení tabulky běhů z veřejných agregátů."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mediparse.application.run_table import EvaluatedRow, RunTable
from mediparse.entrypoints.cli import configure_logging, refusing_invalid_input
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.infrastructure.data_access_guard import check_inputs_access
from mediparse.infrastructure.file_digest import FileArtifact, LoadedFile
from mediparse.infrastructure.metrics_table import ParquetMetricsTable, ParquetRunTable
from mediparse.infrastructure.run_manifest_file import load_evaluation_manifest

if TYPE_CHECKING:
    from collections.abc import Mapping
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
    return run(environ=os.environ, paths=paths)


@refusing_invalid_input
def run(*, environ: Mapping[str, str], paths: RunTablePaths) -> ExitCode:
    """Ověří přístup ke vstupům a složí tabulku běhů.

    Returns:
        OK po zápisu, REFUSED pro neplatné nebo nepřístupné vstupy.
    """
    check_inputs_access(environ, (*paths.metrics, *paths.evaluations))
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
