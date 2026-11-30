"""Vstupní bod kroku Snakemake ``train_model``: model a predikce odložených zpráv.

Cesty určuje pravidlo; skript workflow jen rozbalí objekt ``snakemake`` a zavolá
``main``. Čte kohortu, proto běží tam, kde jsou data.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

from mediparse.application.model_training_run import ModelTrainingRun
from mediparse.entrypoints.cli import configure_logging, refusing_invalid_input
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.entrypoints.model_corpus import FileModelCorpora
from mediparse.infrastructure.data_access_guard import check_inputs_access
from mediparse.infrastructure.diagnosis_candidates_file import CandidatesNormalizations
from mediparse.infrastructure.file_digest import FileArtifact, LoadedFile
from mediparse.infrastructure.json_file import JsonModelFile
from mediparse.infrastructure.nvml_gpu import MonitoredHardware
from mediparse.infrastructure.package_versions import InstalledEnvironment
from mediparse.infrastructure.prediction_table import ParquetPredictionTable
from mediparse.infrastructure.sklearn_classifier import (
    LinearSvmTrainers,
    SkopsModelFile,
)
from mediparse.infrastructure.source_revision import revision_source
from mediparse.infrastructure.training_config import load_training_config

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from mediparse.domain.environment import SourceRevision
    from mediparse.entrypoints.model_corpus_paths import ModelCorpusPaths

PACKAGES: Final = (
    "python",
    "numpy",
    "scipy",
    "scikit-learn",
    "skops",
    "pyarrow",
    "pydantic",
    "snakemake",
)


@dataclass(frozen=True, kw_only=True)
class TrainingPaths:
    """Vstupní a výstupní cesty tréninku modelu."""

    corpus: ModelCorpusPaths
    config: Path
    model: Path
    predictions: Path
    manifest: Path
    costs: Path


def main(*, paths: TrainingPaths, log: Path) -> ExitCode:
    """Krok pravidla: diagnostika do souboru logu pravidla.

    Returns:
        Návratový kód kroku.
    """
    configure_logging(log)
    return run(
        environ=os.environ,
        paths=paths,
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        cuda_device_order=os.environ.get("CUDA_DEVICE_ORDER"),
        revision=revision_source(os.environ, Path.cwd()),
    )


@refusing_invalid_input
def run(
    *,
    environ: Mapping[str, str],
    paths: TrainingPaths,
    revision: Callable[[], SourceRevision],
    cuda_visible_devices: str | None,
    cuda_device_order: str | None,
) -> ExitCode:
    """Složí use case z tabulky, configu, souboru splitu a adaptérů scikit-learn a spustí trénink.

    Returns:
        OK po uložení modelu, predikcí, manifestu a nákladů; REFUSED pro chybějící nebo
        neplatnou tabulku, config, kandidáty (při zapnuté normalizaci), lexikon a soubor splitu,
        pro nečitelnou revizi zdroje, nezjistitelný HW stroje, selhání měření GPU
        a pro neoznačená data v prostředí, které nesmí číst MIMIC. Odmítne také chybějící
        zdroj parametrů.

    """
    check_inputs_access(environ, paths.corpus.data)
    ModelTrainingRun(
        config=LoadedFile(paths.config, load_training_config),
        environment=InstalledEnvironment(PACKAGES, revision),
        corpora=FileModelCorpora(paths.corpus),
        normalizations=CandidatesNormalizations(paths.corpus.candidates),
        trainers=LinearSvmTrainers(),
        store=SkopsModelFile(paths.model),
        predictions=ParquetPredictionTable(paths.predictions),
        hardware=MonitoredHardware(cuda_visible_devices, cuda_device_order),
        predictions_file=FileArtifact(paths.predictions),
        model_file=FileArtifact(paths.model),
        manifest=JsonModelFile(paths.manifest),
        costs=JsonModelFile(paths.costs),
    ).run()
    return ExitCode.OK
