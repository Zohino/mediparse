"""Vstupní bod kroku Snakemake ``evaluate_model``: metriky z predikcí.

Cesty určuje pravidlo; skript workflow jen rozbalí objekt ``snakemake`` a zavolá
``main``. Čte i zprávy a split, aby ověřil úplnost predikcí a odvodil pravdu z labelů;
u reálné kohorty proto běží tam, kde jsou data.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

from mediparse.application.model_evaluation import ModelEvaluation
from mediparse.application.model_evaluation_run import FoldRun, ModelEvaluationRun
from mediparse.entrypoints.cli import configure_logging, refusing_invalid_input
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.infrastructure.data_access_guard import check_inputs_access
from mediparse.infrastructure.file_digest import FileArtifact, LoadedFile
from mediparse.infrastructure.json_file import JsonModelFile
from mediparse.infrastructure.metrics_table import ParquetMetricsTable
from mediparse.infrastructure.note_table import ParquetNoteTable
from mediparse.infrastructure.package_versions import InstalledEnvironment
from mediparse.infrastructure.prediction_table import ParquetPredictionTable
from mediparse.infrastructure.run_manifest_file import load_run_manifest
from mediparse.infrastructure.sklearn_metrics import SklearnScorer
from mediparse.infrastructure.source_revision import revision_source
from mediparse.infrastructure.split_table import ParquetSplitTable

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


@dataclass(frozen=True, kw_only=True)
class EvaluationPaths:
    """Vstupní a výstupní cesty vyhodnocení modelu."""

    predictions: tuple[Path, ...]
    cohort: Path
    split: Path
    training_manifests: tuple[Path, ...]
    metrics: Path
    manifest: Path


def main(*, paths: EvaluationPaths, log: Path) -> ExitCode:
    """Krok pravidla: diagnostika do souboru logu pravidla.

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
    environ: Mapping[str, str],
    paths: EvaluationPaths,
    revision: Callable[[], SourceRevision],
) -> ExitCode:
    """Složí use case z tabulek predikcí, zpráv, splitu a adaptérů scikit-learn.

    Returns:
        OK po zápisu metrik a manifestu; REFUSED pro chybějící či neplatné vstupy,
        nečitelnou revizi, porušenou návaznost na trénink, neúplné predikce
        a pro neoznačená data v prostředí, které nesmí číst MIMIC.

    Raises:
        InvalidInputError: Vstupy neodpovídají tréninku; dekorátor přeloží na REFUSED.
    """
    check_inputs_access(environ, (*paths.predictions, paths.cohort, paths.split))
    ModelEvaluationRun(
        folds=tuple(
            FoldRun(LoadedFile(training, load_run_manifest), FileArtifact(predictions))
            for training, predictions in zip(
                paths.training_manifests, paths.predictions, strict=True
            )
        ),
        environment=InstalledEnvironment(PACKAGES, revision),
        cohort_file=FileArtifact(paths.cohort),
        evaluation=ModelEvaluation(
            predictions=tuple(
                ParquetPredictionTable(path) for path in paths.predictions
            ),
            table=ParquetNoteTable(paths.cohort),
            split=ParquetSplitTable(paths.split),
            scorer=SklearnScorer(),
            metrics=ParquetMetricsTable(paths.metrics),
        ),
        metrics_file=FileArtifact(paths.metrics),
        manifest=JsonModelFile(paths.manifest),
    ).run()
    return ExitCode.OK
