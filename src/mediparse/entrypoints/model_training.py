"""Vstupní bod kroku Snakemake ``train_model``: model a predikce odložených zpráv.

Cesty určuje pravidlo; skript workflow jen rozbalí objekt ``snakemake`` a zavolá
``main``. Čte kohortu, proto běží tam, kde jsou data.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, Self

from mediparse.application.model_training_run import ModelTrainingRun
from mediparse.entrypoints.cli import configure_logging, refusing_invalid_input
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.entrypoints.model_corpus import FileModelCorpora
from mediparse.entrypoints.model_corpus_paths import ModelCorpusPaths
from mediparse.infrastructure.branch_model import BranchTrainers
from mediparse.infrastructure.branch_model_file import BranchModelDirectory
from mediparse.infrastructure.data_access_guard import check_inputs_access
from mediparse.infrastructure.diagnosis_candidates_file import CandidatesNormalizations
from mediparse.infrastructure.file_digest import (
    DirectoryArtifact,
    FileArtifact,
    LoadedFile,
)
from mediparse.infrastructure.json_file import JsonModelFile
from mediparse.infrastructure.matrix_manifest import load_matrix
from mediparse.infrastructure.nvml_gpu import MonitoredHardware
from mediparse.infrastructure.package_versions import (
    InstalledModelEnvironment,
)
from mediparse.infrastructure.prediction_table import ParquetPredictionTable
from mediparse.infrastructure.run_manifest_file import load_stage_refinement_manifest
from mediparse.infrastructure.sklearn_split import StratifiedGroupFolds
from mediparse.infrastructure.source_revision import revision_source
from mediparse.infrastructure.stage_config import load_stage_config
from mediparse.infrastructure.training_config import load_training_settings

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from mediparse.domain.environment import SourceRevision
    from mediparse.domain.identity import Fold, RowId

PACKAGES: Final = (
    "python",
    "numpy",
    "scipy",
    "scikit-learn",
    "threadpoolctl",
    "skops",
    "safetensors",
    "pyarrow",
    "pydantic",
    "snakemake",
)


@dataclass(frozen=True, kw_only=True)
class TrainingPaths:
    """Vstupní a výstupní cesty tréninku modelu."""

    corpus: ModelCorpusPaths
    settings: Path
    matrix: Path
    refinement: Path
    stage: Path
    model: Path
    predictions: Path
    manifest: Path
    costs: Path

    @classmethod
    def of(
        cls,
        inputs: Mapping[str, str],
        outputs: Mapping[str, str],
        params: Mapping[str, object],
    ) -> Self:
        """Složí cesty ze vstupů, výstupů a parametrů pravidla.

        Returns:
            Cesty tréninku včetně matice předané parametrem.
        """
        return cls(
            corpus=ModelCorpusPaths(
                **{
                    name: Path(inputs[name])
                    for name in ("cohort", "lemmas", "candidates", "lexicon", "split")
                },
                **{
                    name: Path(inputs[name]) if inputs.get(name) else None
                    for name in ("translation", "lemmatization")
                },
            ),
            settings=Path(inputs["settings"]),
            matrix=Path(str(params["matrix"])),
            refinement=Path(inputs["refinement"]),
            stage=Path(inputs["stage"]),
            **{
                name: Path(outputs[name])
                for name in ("model", "predictions", "manifest", "costs")
            },
        )


def main(
    *, paths: TrainingPaths, row_id: RowId, fold: Fold, gpus: int, log: Path
) -> ExitCode:
    """Krok pravidla: diagnostika do souboru logu pravidla.

    Returns:
        Návratový kód kroku.
    """
    # Monitor měří celé zařízení; CPU job by si připsal energii souběžné sítě.
    if gpus == 0:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    configure_logging(log)
    return run(
        environ=os.environ,
        paths=paths,
        row_id=row_id,
        fold=fold,
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        cuda_device_order=os.environ.get("CUDA_DEVICE_ORDER"),
        revision=revision_source(os.environ, Path.cwd()),
    )


# Identita běhu a provozní vstupy jsou nezávislé argumenty composition rootu.
@refusing_invalid_input
def run(  # ruff: ignore[too-many-arguments]
    *,
    environ: Mapping[str, str],
    paths: TrainingPaths,
    row_id: RowId,
    fold: Fold,
    revision: Callable[[], SourceRevision],
    cuda_visible_devices: str | None,
    cuda_device_order: str | None,
) -> ExitCode:
    """Složí trénink pěti diagnóz z configů, korpusu a adaptérů zvolené rodiny.

    Returns:
        OK po uložení modelu, predikcí, manifestu a nákladů; REFUSED pro chybějící nebo
        neplatnou tabulku, config, kandidáty (při zapnuté normalizaci), lexikon a soubor splitu,
        pro nečitelnou revizi zdroje, nezjistitelný HW stroje, selhání měření GPU
        a pro neoznačená data v prostředí, které nesmí číst MIMIC. Odmítne také chybějící
        zdroj parametrů, neznámý řádek a cizí původ doladění.

    """
    check_inputs_access(environ, paths.corpus.data)
    stage = LoadedFile(paths.stage, load_stage_config)
    # DUA: fastText a joblib nesmí zapisovat dočasná data mimo chráněné resources.
    scratch = paths.model.parent / "scratch"
    ModelTrainingRun(
        stage=stage,
        partitioner=StratifiedGroupFolds(),
        row_id=row_id,
        fold=fold,
        settings=LoadedFile(paths.settings, load_training_settings),
        matrix=LoadedFile(paths.matrix, load_matrix),
        refinement=LoadedFile(paths.refinement, load_stage_refinement_manifest),
        environment=InstalledModelEnvironment(PACKAGES, revision),
        corpora=FileModelCorpora(paths.corpus),
        normalizations=CandidatesNormalizations(paths.corpus.candidates),
        trainers=BranchTrainers(scratch),
        store=BranchModelDirectory(paths.model),
        predictions=ParquetPredictionTable(paths.predictions),
        hardware=MonitoredHardware(cuda_visible_devices, cuda_device_order),
        predictions_file=FileArtifact(paths.predictions),
        model_file=DirectoryArtifact(paths.model),
        manifest_file=FileArtifact(paths.manifest),
        manifest=JsonModelFile(paths.manifest),
        costs=JsonModelFile(paths.costs),
    ).run()
    return ExitCode.OK
