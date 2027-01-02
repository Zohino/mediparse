"""Konvenční cesty a provozní volby ladění a doladění stupňů."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Self

import typer

from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.identity import ensure_stage_name
from mediparse.domain.language import Language
from mediparse.domain.model_input import TextForm
from mediparse.entrypoints.cli import check_private_paths
from mediparse.entrypoints.model_corpus_paths import ModelCorpusPaths

StageArgument = Annotated[
    str,
    typer.Argument(
        metavar="STAGE", help="Jméno stupně; konfigurace config/stage_<stupeň>.json."
    ),
]
LanguageOption = Annotated[
    Language,
    typer.Option(help="Jazyk korpusu doladění."),
]
TextFormOption = Annotated[TextForm, typer.Option(help="Podoba textu doladění.")]
ScratchOption = Annotated[
    Path | None,
    typer.Option(
        help="Dočasné soubory na rychlém disku mimo results/. Výchozí: <data>/screening/scratch při ladění, <data>/refinement/scratch při anglickém a <data>/refinement/<jazyk>-<podoba>/scratch při českém doladění."
    ),
]
JobsOption = Annotated[
    int,
    typer.Option(
        min=1,
        max=len(Diagnosis),
        help=(
            "Procesy nezávislých fitů: diagnózy u klasiky a fastTextu, "
            "foldy u MultiResCNN (nejvýš jeden fold na GPU, fold i na GPU i mod počet GPU). "
            "Výsledky na počtu nezávisí. Stupeň 4 --jobs nepoužívá; souběh řídí concurrent_trials v configu."
        ),
    ),
]


def stage_config_path(stage: str) -> Path:
    """Odvodí cestu vědeckého configu stupně.

    Returns:
        Relativní cesta v repozitáři.
    """
    return Path(f"config/stage_{stage}.json")


def refinement_manifest_path(
    stage: str, results: Path, language: Language, text_form: TextForm
) -> Path:
    """Odvodí cestu veřejného manifestu doladění.

    Returns:
        Cesta manifestu stupně pod výsledky.
    """
    return _refinement_root(results, language, text_form) / f"{stage}_manifest.json"


def _refinement_root(root: Path, language: Language, text_form: TextForm) -> Path:
    if language is Language.EN and text_form is TextForm.DICTIONARY:
        return root / "refinement"
    return root / "refinement" / f"{language}-{text_form}"


def screening_manifest_path(stage: str, results: Path) -> Path:
    """Odvodí cestu veřejného manifestu screeningu.

    Returns:
        Cesta manifestu stupně pod výsledky.
    """
    return results / f"screening/{stage}_trials_manifest.json"


def experiment_row_paths(
    experiment: Path, row: str, fold: int | str
) -> dict[str, Path]:
    """Odvodí veřejné soubory řádku a měření jeho foldu.

    Returns:
        Cesty metrik, manifestů, nákladů a benchmarků experimentu.
    """
    root = experiment / row
    fold_root = root / f"fold-{fold}"
    return {
        "training_manifest": fold_root / "run_manifest.json",
        "training_costs": fold_root / "training_costs.json",
        "inference_costs": fold_root / "inference_costs.json",
        "inference_manifest": fold_root / "inference_manifest.json",
        "cpu_inference_costs": fold_root / "inference_costs_cpu.json",
        "cpu_inference_manifest": fold_root / "inference_manifest_cpu.json",
        "cpu_inference_benchmark": fold_root / "benchmarks/infer_model_cpu.tsv",
        "training_benchmark": fold_root / "benchmarks/train_model.tsv",
        "inference_benchmark": fold_root / "benchmarks/infer_model.tsv",
        "metrics": root / "metrics.parquet",
        "evaluation_manifest": root / "evaluation_manifest.json",
    }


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
            InvalidInputError: Jméno stupně je neplatné nebo soukromá cesta leží pod výsledky.
        """
        ensure_stage_name(stage)
        scratch = scratch if scratch is not None else data / "screening/scratch"
        paths = cls(
            corpus=ModelCorpusPaths.by_convention(data=data),
            config=stage_config_path(stage),
            out=results / f"screening/{stage}_trials.parquet",
            predictions=data / f"screening/{stage}_trial_predictions.parquet",
            checkpoint=data / f"screening/{stage}_trials_checkpoint",
            manifest=screening_manifest_path(stage, results),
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
    """Konvenční vstupy ladění a soukromé i veřejné výstupy doladění."""

    language: Language
    text_form: TextForm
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
    def by_convention(  # ruff: ignore[too-many-arguments]
        cls,
        *,
        stage: str,
        data: Path,
        results: Path,
        language: Language,
        text_form: TextForm,
        scratch: Path | None = None,
    ) -> Self:
        """Odvodí cesty stupně z kořenů dat a výsledků.

        Returns:
            Úplné cesty kroku.

        Raises:
            InvalidInputError: Jméno stupně je neplatné nebo soukromá cesta leží pod výsledky.
        """
        scratch = (
            scratch
            if scratch is not None
            else _refinement_root(data, language, text_form) / "scratch"
        )
        paths = StageTuningPaths.by_convention(
            stage=stage, data=data, results=results, scratch=scratch
        )
        refined = cls(
            language=language,
            text_form=text_form,
            corpus=ModelCorpusPaths.by_convention(
                data=data, language=language, results=results
            ),
            config=paths.config,
            stage_results=paths.out,
            stage_manifest=paths.manifest,
            refinement=Path("config/refinement.json"),
            matrix=Path("config/matrix.json"),
            out=_refinement_root(results, language, text_form)
            / f"{stage}_trials.parquet",
            predictions=_refinement_root(data, language, text_form)
            / f"{stage}_trial_predictions.parquet",
            checkpoint=_refinement_root(data, language, text_form)
            / f"{stage}_checkpoint",
            manifest=refinement_manifest_path(stage, results, language, text_form),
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
