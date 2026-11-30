"""Sdílené skládání adaptérů a pracovních argumentů nástrojů stupně."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Final, Self

import typer

from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.inputs import InvalidInputError
from mediparse.entrypoints.cli import check_private_paths
from mediparse.entrypoints.model_corpus_paths import ModelCorpusPaths
from mediparse.infrastructure.diagnosis_candidates_file import (
    text_normalization,
)
from mediparse.infrastructure.hf_encoder import ENCODER_PACKAGES, HfMeanEncoder
from mediparse.infrastructure.note_embeddings import NoteEmbeddings
from mediparse.infrastructure.package_versions import installed_versions
from mediparse.infrastructure.sklearn_stage import SklearnStageScorer
from mediparse.infrastructure.torch_device import (
    NETWORK_PACKAGES,
    DevicePool,
    require_device,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from mediparse.domain.clinical_text import TextNormalization
    from mediparse.domain.representation import EncoderSpec
    from mediparse.domain.stage_tuning import StageTuningConfig


PACKAGES: Final = (
    "python",
    "numpy",
    "scipy",
    "scikit-learn",
    "lightgbm",
    "fasttext",
    "gensim",
    "joblib",
    "threadpoolctl",
    "optuna",
    "pyarrow",
    "pydantic",
)


def check_work_paths(*, scratch: Path, embeddings: Path, checkpoint: Path) -> None:
    """Ověří oddělení dočasných souborů od checkpointu.

    Raises:
        InvalidInputError: Scratch nebo cache leží uvnitř checkpointu.
    """
    # Pracovní adaptéry zakládají adresáře dřív než checkpoint zapíše svůj klíč.
    for path in (scratch, embeddings):
        if path.resolve().is_relative_to(checkpoint.resolve()):
            msg = "Scratch a cache embeddingů musí ležet mimo adresář checkpointu."
            raise InvalidInputError(msg)


def stage_normalizations(
    candidates: Path, config: StageTuningConfig
) -> dict[str, TextNormalization | None]:
    """Načte slovníky reprezentací společné pro scorer i manifest.

    Returns:
        Normalizace podle jména reprezentace.
    """
    return {
        name: text_normalization(candidates, level)
        for name, level in config.text_preprocessing.items()
    }


def stage_packages(config: StageTuningConfig) -> dict[str, str]:
    """Ověří zařízení a zjistí verze knihoven stupně.

    Returns:
        Balíčky pro manifest a klíč checkpointu.
    """
    for spec in config.encoders:
        require_device(spec.device)
    if config.network is not None:
        require_device(config.network.device)
    versions = installed_versions(ENCODER_PACKAGES) if config.encoders else {}
    packages = installed_versions(PACKAGES) | versions
    if config.network is not None:
        packages |= installed_versions(NETWORK_PACKAGES)
    return packages


# Cesty, encoder a počet procesů jsou nezávislé provozní vstupy composition root.
def stage_scorer(  # ruff: ignore[too-many-arguments]
    config: StageTuningConfig,
    normalizations: Mapping[str, TextNormalization | None],
    *,
    embeddings: Path,
    scratch: Path,
    versions: Mapping[str, str],
    encoders: Callable[[EncoderSpec], HfMeanEncoder],
    jobs: int,
) -> SklearnStageScorer:
    """Složí scorer se společnou cache embeddingů.

    Returns:
        Adaptér pro kontrolu i ladění bodů stupně.
    """
    return SklearnStageScorer(
        config,
        normalizations,
        config.seed,
        scratch,
        NoteEmbeddings(
            embeddings,
            {name: versions[name] for name in ENCODER_PACKAGES}
            if config.encoders
            else {},
            lambda spec: encoders(spec).embed,
        ),
        jobs=jobs,
        devices=DevicePool.of(config.encoders[0].device, config.concurrent_trials)
        if config.transformer is not None
        else None,
    )


ScratchOption = Annotated[
    Path | None, typer.Option(help="Dočasné soubory na rychlém disku mimo results/.")
]
JobsOption = Annotated[
    int,
    typer.Option(
        min=1,
        max=len(Diagnosis),
        help="Počet nezávislých fitů; souběh transformerů řídí config.",
    ),
]


@dataclass(frozen=True, kw_only=True)
class StageTuningPaths:
    """Společná konvence vstupů a výstupů ladění."""

    corpus: ModelCorpusPaths
    config: Path
    out: Path
    predictions: Path
    checkpoint: Path
    manifest: Path
    embeddings: Path
    scratch: Path

    @classmethod
    def by_convention(
        cls, *, stage: str, data: Path, results: Path, scratch: Path | None = None
    ) -> Self:
        """Odvodí společné vstupy a výstupy ladění stupně.

        Returns:
            Pole cest ladění; doladění jeho výstupy použije jako vstupy.

        Raises:
            InvalidInputError: Jméno stupně obsahuje cestu nebo jiný nepovolený znak.
        """
        if re.fullmatch(r"[a-z0-9_]+", stage) is None:
            msg = f"Neplatné jméno stupně: {stage}"
            raise InvalidInputError(msg)
        scratch = scratch if scratch is not None else data / "screening/scratch"
        paths = cls(
            corpus=ModelCorpusPaths.by_convention(data=data),
            config=Path(f"config/stage_{stage}.json"),
            out=results / f"screening/{stage}_trials.parquet",
            predictions=data / f"screening/{stage}_trial_predictions.parquet",
            checkpoint=data / f"screening/{stage}_trials_checkpoint",
            manifest=results / f"screening/{stage}_trials_manifest.json",
            embeddings=data / "screening/embeddings",
            scratch=scratch,
        )
        check_private_paths(
            *paths.corpus.data,
            paths.predictions,
            paths.checkpoint,
            paths.embeddings,
            paths.scratch,
            results=results,
        )
        return paths


@dataclass(frozen=True, kw_only=True)
class StageRefinementPaths:
    """Explicitní cesty vstupů, výstupů a checkpointu stupně."""

    corpus: ModelCorpusPaths
    config: Path
    stage_results: Path
    stage_manifest: Path
    refinement: Path
    matrix: Path
    out: Path
    predictions: Path
    checkpoint: Path
    manifest: Path
    embeddings: Path
    scratch: Path

    @classmethod
    def by_convention(
        cls, *, stage: str, data: Path, results: Path, scratch: Path | None = None
    ) -> Self:
        """Odvodí cesty stupně z kořenů dat a výsledků.

        Returns:
            Úplné cesty kroku.
        """
        scratch = scratch if scratch is not None else data / "refinement/scratch"
        paths = StageTuningPaths.by_convention(
            stage=stage, data=data, results=results, scratch=scratch
        )
        refined = cls(
            corpus=paths.corpus,
            config=paths.config,
            stage_results=paths.out,
            stage_manifest=paths.manifest,
            refinement=Path("config/refinement.json"),
            matrix=Path("config/matrix.json"),
            out=results / f"refinement/{stage}_trials.parquet",
            predictions=data / f"refinement/{stage}_trial_predictions.parquet",
            checkpoint=data / f"refinement/{stage}_checkpoint",
            manifest=results / f"refinement/{stage}_manifest.json",
            embeddings=paths.embeddings,
            scratch=paths.scratch,
        )
        check_private_paths(
            *refined.corpus.data,
            refined.predictions,
            refined.checkpoint,
            refined.embeddings,
            refined.scratch,
            results=results,
        )
        return refined
