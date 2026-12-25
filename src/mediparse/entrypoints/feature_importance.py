"""Vstupní bod výkladu slovního NB-SVM na odložených foldech."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, Self, cast

from mediparse.application.feature_importance import FeatureImportance, MeasuredFold
from mediparse.application.run_table import EvaluatedRow
from mediparse.domain.feature_importance import CANDIDATE_FEATURES
from mediparse.entrypoints.cli import configure_logging, refusing_invalid_input
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.entrypoints.model_corpus import FileInputTables
from mediparse.infrastructure.branch_model_file import BranchModelDirectory
from mediparse.infrastructure.data_access_guard import check_inputs_access
from mediparse.infrastructure.feature_importance_table import (
    ParquetFeatureImportanceTable,
)
from mediparse.infrastructure.file_digest import (
    DirectoryArtifact,
    FileArtifact,
    LoadedFile,
)
from mediparse.infrastructure.json_file import JsonModelFile
from mediparse.infrastructure.measurement_files import load_inference_manifest
from mediparse.infrastructure.metrics_table import ParquetMetricsTable
from mediparse.infrastructure.package_versions import InstalledEnvironment
from mediparse.infrastructure.prediction_table import ParquetPredictionTable
from mediparse.infrastructure.run_manifest_file import (
    load_evaluation_manifest,
    load_run_manifest,
)
from mediparse.infrastructure.source_revision import revision_source
from mediparse.infrastructure.word_ngram_features import WordNgramFeatures

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from mediparse.domain.environment import SourceRevision

PACKAGES: Final = (
    "python",
    "numpy",
    "scikit-learn",
    "safetensors",
    "pyarrow",
    "pydantic",
    "snakemake",
)


@dataclass(frozen=True, kw_only=True)
class FeatureImportancePaths:
    """Vstupy všech foldů jednoho řádku a veřejné výstupy."""

    models: tuple[Path, ...]
    predictions: tuple[Path, ...]
    training_manifests: tuple[Path, ...]
    inference_manifests: tuple[Path, ...]
    metrics: Path
    evaluation: Path
    cohort: Path
    lemmas: Path
    lexicon: Path
    output: Path
    manifest: Path

    @classmethod
    def of(
        cls, inputs: Mapping[str, str | Sequence[str]], outputs: Mapping[str, str]
    ) -> Self:
        """Převede pojmenované vstupy a výstupy pravidla na cesty.

        Returns:
            Cesty jednoho výkladu včetně uspořádaných vstupů foldů.
        """
        return cls(
            models=tuple(map(Path, inputs["models"])),
            predictions=tuple(map(Path, inputs["predictions"])),
            training_manifests=tuple(map(Path, inputs["training_manifests"])),
            inference_manifests=tuple(map(Path, inputs["inference_manifests"])),
            **{
                name: Path(cast("str", inputs[name]))
                for name in ("metrics", "evaluation", "cohort", "lemmas", "lexicon")
            },
            output=Path(outputs["importance"]),
            manifest=Path(outputs["manifest"]),
        )


def main(*, paths: FeatureImportancePaths, log: Path) -> ExitCode:
    """Nastaví logování a složí krok.

    Returns:
        Návratový kód kroku.
    """
    configure_logging(log)
    return run(
        paths=paths,
        environ=os.environ,
        revision=revision_source(os.environ, Path.cwd()),
    )


@refusing_invalid_input
def run(
    *,
    paths: FeatureImportancePaths,
    environ: Mapping[str, str],
    revision: Callable[[], SourceRevision],
) -> ExitCode:
    """Ověří přístup k datům a zapíše veřejný výklad modelu.

    Returns:
        OK po zápisu; REFUSED pro neplatné vstupy nebo zakázaný přístup.
    """
    check_inputs_access(
        environ, (paths.cohort, paths.lemmas, *paths.models, *paths.predictions)
    )
    FeatureImportance(
        row=EvaluatedRow(
            LoadedFile(paths.evaluation, load_evaluation_manifest),
            ParquetMetricsTable(paths.metrics),
            FileArtifact(paths.metrics),
        ),
        folds=tuple(
            MeasuredFold(
                LoadedFile(training, load_run_manifest),
                LoadedFile(inference, load_inference_manifest),
                ParquetPredictionTable(predictions),
                FileArtifact(predictions),
                DirectoryArtifact(model),
                WordNgramFeatures(BranchModelDirectory(model), CANDIDATE_FEATURES),
            )
            for model, predictions, training, inference in zip(
                paths.models,
                paths.predictions,
                paths.training_manifests,
                paths.inference_manifests,
                strict=True,
            )
        ),
        tables=FileInputTables(paths.cohort, paths.lemmas, paths.lexicon),
        sink=ParquetFeatureImportanceTable(paths.output),
        importance_file=FileArtifact(paths.output),
        environment=InstalledEnvironment(PACKAGES, revision),
        manifest=JsonModelFile(paths.manifest),
    ).run()
    return ExitCode.OK
