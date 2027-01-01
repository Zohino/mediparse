"""Vstupní bod skórování validační části uloženým modelem."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Self

from mediparse.application.validation_scoring import ValidationScoring
from mediparse.entrypoints.cli import configure_logging, refusing_invalid_input
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.entrypoints.model_corpus import FileInputTables
from mediparse.infrastructure.branch_model_file import BranchModelDirectory
from mediparse.infrastructure.data_access_guard import check_inputs_access
from mediparse.infrastructure.file_digest import (
    DirectoryArtifact,
    FileArtifact,
    LoadedFile,
)
from mediparse.infrastructure.json_file import JsonModelFile
from mediparse.infrastructure.measurement_files import load_inference_manifest
from mediparse.infrastructure.package_versions import TrainedModelEnvironment
from mediparse.infrastructure.prediction_table import ParquetPredictionTable
from mediparse.infrastructure.run_manifest_file import load_run_manifest
from mediparse.infrastructure.sklearn_split import StratifiedGroupFolds
from mediparse.infrastructure.source_revision import revision_source
from mediparse.infrastructure.split_table import ParquetSplitTable
from mediparse.infrastructure.torch_device import require_device

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from mediparse.domain.environment import SourceRevision
    from mediparse.domain.representation import Device


@dataclass(frozen=True, kw_only=True)
class ValidationScoringPaths:
    """Cesty vstupů tréninku a soukromých validačních skóre."""

    cohort: Path
    lemmas: Path
    split: Path
    model: Path
    predictions: Path
    training_manifest: Path
    inference_manifest: Path
    lexicon: Path
    scores: Path
    manifest: Path

    @classmethod
    def of(cls, inputs: Mapping[str, str], outputs: Mapping[str, str]) -> Self:
        """Převede cesty pravidla.

        Returns:
            Cesty validačního skórování.
        """
        return cls(
            **{
                name: Path(inputs[name])
                for name in (
                    "cohort",
                    "lemmas",
                    "split",
                    "model",
                    "predictions",
                    "training_manifest",
                    "inference_manifest",
                    "lexicon",
                )
            },
            **{name: Path(outputs[name]) for name in ("scores", "manifest")},
        )


def main(*, paths: ValidationScoringPaths, device: Device, log: Path) -> ExitCode:
    """Nastaví logování a spustí skórování.

    Returns:
        Návratový kód kroku.
    """
    configure_logging(log)
    return run(
        paths=paths,
        device=device,
        environ=os.environ,
        revision=revision_source(os.environ, Path.cwd()),
    )


@refusing_invalid_input
def run(
    *,
    paths: ValidationScoringPaths,
    device: Device,
    environ: Mapping[str, str],
    revision: Callable[[], SourceRevision],
) -> ExitCode:
    """Ověří přístup k datům a složí skórování validace.

    Returns:
        OK po zápisu, REFUSED pro neplatné vstupy.
    """
    check_inputs_access(
        environ,
        (paths.cohort, paths.lemmas, paths.split, paths.model, paths.predictions),
    )
    if device == "cuda":
        require_device(device)
    ValidationScoring(
        training=LoadedFile(paths.training_manifest, load_run_manifest),
        inference=LoadedFile(paths.inference_manifest, load_inference_manifest),
        tables=FileInputTables(paths.cohort, paths.lemmas, paths.lexicon),
        split=ParquetSplitTable(paths.split),
        partitioner=StratifiedGroupFolds(),
        predictions_file=FileArtifact(paths.predictions),
        model=BranchModelDirectory(paths.model, device=device),
        model_file=DirectoryArtifact(paths.model),
        scores=ParquetPredictionTable(paths.scores),
        scores_file=FileArtifact(paths.scores),
        environment=TrainedModelEnvironment(revision),
        manifest=JsonModelFile(paths.manifest),
    ).run()
    return ExitCode.OK
