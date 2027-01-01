"""Vstupní bod kalibrace hlavních modelů."""

from __future__ import annotations

import os
from dataclasses import dataclass
from itertools import batched
from pathlib import Path
from typing import TYPE_CHECKING, Final

from mediparse.application.calibration_table import CalibrationTable, ValidationFile
from mediparse.application.predicted_rows import PredictionFile
from mediparse.domain.calibration import CalibrationMethod
from mediparse.entrypoints.cli import configure_logging, refusing_invalid_input
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.entrypoints.predicted_rows import predicted_rows
from mediparse.infrastructure.calibration_plan_file import load_calibration_plan
from mediparse.infrastructure.calibration_table import (
    ParquetCalibrationBinTable,
    ParquetCalibrationTable,
)
from mediparse.infrastructure.data_access_guard import check_inputs_access
from mediparse.infrastructure.file_digest import FileArtifact, LoadedFile
from mediparse.infrastructure.isotonic_calibrator import IsotonicCalibrator
from mediparse.infrastructure.json_file import JsonModelFile
from mediparse.infrastructure.measurement_files import load_validation_manifest
from mediparse.infrastructure.note_table import ParquetNoteTable
from mediparse.infrastructure.package_versions import InstalledEnvironment
from mediparse.infrastructure.platt_calibrator import LogisticPlattCalibrator
from mediparse.infrastructure.prediction_table import ParquetPredictionTable
from mediparse.infrastructure.sklearn_split import StratifiedGroupFolds
from mediparse.infrastructure.source_revision import revision_source

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from mediparse.domain.environment import SourceRevision

PACKAGES: Final = (
    "python",
    "numpy",
    "scipy",
    "scikit-learn",
    "pyarrow",
    "pydantic",
    "snakemake",
)

CALIBRATORS: Final = {
    CalibrationMethod.PLATT: LogisticPlattCalibrator(),
    CalibrationMethod.ISOTONIC: IsotonicCalibrator(),
}


@dataclass(frozen=True, kw_only=True)
class CalibrationTablePaths:
    """Predikce po řádcích a foldech, ověřené evaluace a výstupy."""

    predictions: tuple[Path, ...]
    folds: int
    metrics: tuple[Path, ...]
    evaluations: tuple[Path, ...]
    plan: Path
    cohort: Path
    scores: tuple[Path, ...]
    validations: tuple[Path, ...]
    bins: Path
    output: Path
    manifest: Path


def main(*, paths: CalibrationTablePaths, log: Path) -> ExitCode:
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
    paths: CalibrationTablePaths,
    environ: Mapping[str, str],
    revision: Callable[[], SourceRevision],
) -> ExitCode:
    """Ověří přístup k datům a zapíše veřejnou tabulku kalibrace.

    Returns:
        OK po zápisu; REFUSED pro neplatné vstupy nebo zakázaný přístup.
    """
    check_inputs_access(environ, (*paths.predictions, *paths.scores, paths.cohort))
    validation_files = tuple(
        ValidationFile(
            LoadedFile(manifest, load_validation_manifest),
            PredictionFile(ParquetPredictionTable(scores), FileArtifact(scores)),
        )
        for manifest, scores in zip(paths.validations, paths.scores, strict=True)
    )
    CalibrationTable(
        rows=predicted_rows(
            predictions=paths.predictions,
            metrics=paths.metrics,
            evaluations=paths.evaluations,
            folds=paths.folds,
        ),
        notes=ParquetNoteTable(paths.cohort),
        cohort_file=FileArtifact(paths.cohort),
        validations=tuple(batched(validation_files, paths.folds, strict=True)),
        calibrators=CALIBRATORS,
        plan=LoadedFile(paths.plan, load_calibration_plan),
        partitioner=StratifiedGroupFolds(),
        sink=ParquetCalibrationTable(paths.output),
        bins_sink=ParquetCalibrationBinTable(paths.bins),
        calibration_file=FileArtifact(paths.output),
        bins_file=FileArtifact(paths.bins),
        environment=InstalledEnvironment(PACKAGES, revision),
        manifest=JsonModelFile(paths.manifest),
    ).run()
    return ExitCode.OK
