"""Konvenční cesty a provozní volby ladění a doladění stupňů."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Self

import typer

from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.inputs import InvalidInputError
from mediparse.entrypoints.cli import check_private_paths
from mediparse.entrypoints.model_corpus_paths import ModelCorpusPaths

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
