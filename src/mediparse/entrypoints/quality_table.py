"""Vstupní bod párových intervalů kvality hlavních modelů."""

from __future__ import annotations

import os
from dataclasses import dataclass
from itertools import batched
from pathlib import Path
from typing import TYPE_CHECKING, Final

from mediparse.application.quality_table import PredictionFile, QualityRow, QualityTable
from mediparse.application.run_table import EvaluatedRow
from mediparse.entrypoints.cli import configure_logging, refusing_invalid_input
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.infrastructure.bootstrap_plan_file import load_bootstrap_plan
from mediparse.infrastructure.data_access_guard import check_inputs_access
from mediparse.infrastructure.file_digest import FileArtifact, LoadedFile
from mediparse.infrastructure.json_file import JsonModelFile
from mediparse.infrastructure.metrics_table import ParquetMetricsTable
from mediparse.infrastructure.note_table import ParquetNoteTable
from mediparse.infrastructure.package_versions import InstalledEnvironment
from mediparse.infrastructure.patient_bootstrap import PatientQualityBootstrap
from mediparse.infrastructure.prediction_table import ParquetPredictionTable
from mediparse.infrastructure.quality_table import ParquetQualityTable
from mediparse.infrastructure.run_manifest_file import load_evaluation_manifest
from mediparse.infrastructure.source_revision import revision_source

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from mediparse.domain.environment import SourceRevision

PACKAGES: Final = ("python", "numpy", "pyarrow", "pydantic", "snakemake")


@dataclass(frozen=True, kw_only=True)
class QualityTablePaths:
    """Predikce po řádcích a foldech, ověřené evaluace a výstupy."""

    predictions: tuple[Path, ...]
    folds: int
    metrics: tuple[Path, ...]
    evaluations: tuple[Path, ...]
    cohort: Path
    plan: Path
    output: Path
    manifest: Path


def main(*, paths: QualityTablePaths, log: Path) -> ExitCode:
    """Nastaví logování a složí krok.

    Returns:
        Návratový kód kroku.
    """
    configure_logging(log)
    return run(
        environ=os.environ,
        paths=paths,
        revision=revision_source(os.environ, Path.cwd()),
    )


@refusing_invalid_input
def run(
    *,
    paths: QualityTablePaths,
    environ: Mapping[str, str],
    revision: Callable[[], SourceRevision],
) -> ExitCode:
    """Ověří přístup k datům a zapíše veřejnou tabulku kvality.

    Returns:
        OK po zápisu; REFUSED pro neplatné vstupy nebo zakázaný přístup.
    """
    check_inputs_access(environ, (*paths.predictions, paths.cohort))
    QualityTable(
        rows=tuple(
            QualityRow(
                EvaluatedRow(
                    LoadedFile(evaluation, load_evaluation_manifest),
                    ParquetMetricsTable(metrics),
                    FileArtifact(metrics),
                ),
                tuple(
                    PredictionFile(ParquetPredictionTable(path), FileArtifact(path))
                    for path in predictions
                ),
            )
            for metrics, evaluation, predictions in zip(
                paths.metrics,
                paths.evaluations,
                batched(paths.predictions, paths.folds, strict=True),
                strict=True,
            )
        ),
        notes=ParquetNoteTable(paths.cohort),
        cohort_file=FileArtifact(paths.cohort),
        plan=LoadedFile(paths.plan, load_bootstrap_plan),
        bootstrap=PatientQualityBootstrap(),
        sink=ParquetQualityTable(paths.output),
        quality_file=FileArtifact(paths.output),
        environment=InstalledEnvironment(PACKAGES, revision),
        manifest=JsonModelFile(paths.manifest),
    ).run()
    return ExitCode.OK
