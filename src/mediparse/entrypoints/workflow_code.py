"""Otisky kódu, vstupy pravidel a nároky jobů pro parsování workflow Snakemake."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import mediparse
from mediparse.domain.language import Language
from mediparse.domain.matrix import Ablation
from mediparse.domain.run_manifest import best_refinement
from mediparse.entrypoints.stage_paths import (
    experiment_row_paths,
    refinement_manifest_path,
    screening_manifest_path,
    stage_config_path,
)
from mediparse.infrastructure.branch_threads import branch_threads
from mediparse.infrastructure.code_fingerprint import code_fingerprint as fingerprint
from mediparse.infrastructure.file_digest import file_sha256
from mediparse.infrastructure.matrix_manifest import load_matrix
from mediparse.infrastructure.morphodita_model import CZECH_TAGGER
from mediparse.infrastructure.ner_config import load_ner_config
from mediparse.infrastructure.run_manifest_file import load_stage_refinement_manifest
from mediparse.infrastructure.split_config import load_split_config
from mediparse.infrastructure.stage_config import load_stage_config
from mediparse.infrastructure.training_config import load_training_settings

if TYPE_CHECKING:
    from mediparse.domain.matrix import MatrixRow
    from mediparse.domain.representation import Device
    from mediparse.domain.stage_tuning import Branch, StageTuningConfig


def code_fingerprint(script: str) -> str:
    """Doplní umístění instalovaného balíčku.

    Returns:
        Hexadecimální SHA-256 kódu skriptu a jeho závislostí v balíčku.
    """
    return fingerprint(Path(script), Path(mediparse.__file__).parent)


def file_fingerprint(path: str) -> str:
    """Otiskne obsah vstupu mimo závislosti DAG.

    Returns:
        Hexadecimální SHA-256 obsahu souboru.

    Raises:
        InvalidInputError: Soubor chybí nebo jej nelze přečíst.
    """
    return file_sha256(Path(path))


def lemmatizer_files(language: str) -> list[str]:
    """Vrátí souborové vstupy modelu pro řízení přepočtu lemmatizace.

    Returns:
        Český tagger; anglický model je balíček připnutý v pixi.lock.
    """
    return [str(CZECH_TAGGER.path)] if Language(language) is Language.CS else []


def experiment_runs(matrix: str) -> dict[str, str]:
    """Přečte řádky matice v deklarovaném pořadí.

    Returns:
        Mapa identity řádku na stupeň doladění.
    """
    return {row.id: row.stage for row in load_matrix(Path(matrix)).rows}


def row_languages(matrix: str) -> dict[str, str]:
    """Přečte jazyk každého deklarovaného řádku.

    Returns:
        Mapa identity řádku na jazyk korpusu.
    """
    return {row.id: row.language for row in load_matrix(Path(matrix)).rows}


def _english(matrix: str) -> tuple[MatrixRow, ...]:
    return tuple(
        row for row in load_matrix(Path(matrix)).rows if row.language is Language.EN
    )


def english_rows(matrix: str) -> dict[str, str]:
    """Vybere anglické řádky pro souhrny nad jedinou kohortou.

    Returns:
        Mapa identity anglického řádku na stupeň.
    """
    return {row.id: row.stage for row in _english(matrix)}


def compared_rows(matrix: str) -> list[str]:
    """Vybere nejlepší anglickou podobu každého stupně podle doladění.

    Returns:
        Identity vítězů bez ablace v deklarovaném pořadí matice.
    """
    groups: dict[str, list[str]] = {}
    for row in _english(matrix):
        if row.ablation is None:
            groups.setdefault(row.stage, []).append(row.id)
    selected = set()
    for group in groups.values():
        manifests = {
            row_id: load_stage_refinement_manifest(
                Path(row_stage_inputs(matrix, row_id)["refinement"])
            )
            for row_id in group
        }
        selected.add(best_refinement(manifests))
    return [row.id for row in _english(matrix) if row.id in selected]


def experiment_folds(split: str) -> list[int]:
    """Přečte všechny foldy experimentu.

    Returns:
        Pořadová čísla foldů.
    """
    return list(range(load_split_config(Path(split)).folds))


def row_stage_inputs(matrix: str, row_id: str) -> dict[str, str]:
    """Odvodí souborové vstupy stupně řádku.

    Returns:
        Config stupně a veřejný manifest doladění.
    """
    row = load_matrix(Path(matrix)).row(row_id)
    # Doladění je mimo DAG; i syntetika používá veřejné hyperparametry z MIMIC.
    return {
        "stage": str(stage_config_path(row.stage)),
        "refinement": str(
            refinement_manifest_path(
                row.stage, Path("results"), row.language, row.text_form
            )
        ),
    }


def row_declaration(matrix: str, row_id: str) -> dict[str, object]:
    """Popíše jediný řádek jako parametr pro řízení přepočtu.

    Returns:
        Deklarace řádku a společný rozpočet doladění.
    """
    loaded = load_matrix(Path(matrix))
    return loaded.row(row_id).model_dump(mode="json") | {
        "tuning_trials": loaded.tuning_trials
    }


def _winner_branch(matrix: str, row_id: str) -> tuple[StageTuningConfig, Branch]:
    """Načte config a ověřenou vítěznou větev stupně.

    Returns:
        Config stupně a větev určená pevnými parametry doladění.
    """
    inputs = row_stage_inputs(matrix, row_id)
    config = load_stage_config(Path(inputs["stage"])).for_text_form(
        load_matrix(Path(matrix)).row(row_id).text_form
    )
    branch = config.fixed_branch(
        load_stage_refinement_manifest(Path(inputs["refinement"])).best_params
    )
    return config, branch


def row_threads(matrix: str, row_id: str) -> int:
    """Určí vlákna vítěze stupně.

    Returns:
        Nároky reprezentace a klasifikátoru.
    """
    _, branch = _winner_branch(matrix, row_id)
    return branch_threads(branch)


def row_device(matrix: str, row_id: str, settings: str) -> Device:
    """Určí zařízení vítěze podle nastavení režimu.

    Returns:
        CUDA pro větev se sítí na GPU, jinak CPU.
    """
    config, branch = _winner_branch(matrix, row_id)
    # Zařízení sítě určuje nastavení režimu, ne config stupně (S40c).
    config = config.with_network_device(
        load_training_settings(Path(settings)).network_device
    )
    return "cuda" if "cuda" in config.branch_devices(branch) else "cpu"


def row_gpus(matrix: str, row_id: str, settings: str) -> int:
    """Určí počet GPU vítěze v režimu tréninku.

    Returns:
        Jedna pro CUDA větev, jinak nula.
    """
    return int(row_device(matrix, row_id, settings) == "cuda")


def stage_manifests(matrix: str) -> dict[str, list[str]]:
    """Odvodí unikátní manifesty obou fází ladění řádků.

    Returns:
        Seřazené cesty veřejného doladění a screeningu.
    """
    return {
        "refinements": sorted({
            row_stage_inputs(matrix, row.id)["refinement"] for row in _english(matrix)
        }),
        "screenings": sorted({
            str(screening_manifest_path(row.stage, Path("results")))
            for row in _english(matrix)
        }),
    }


def experiment_outputs() -> dict[str, str]:
    """Sdílí konvenci veřejných výstupů se složením tabulky Pareto.

    Returns:
        Šablony cest s wildcardy Snakemake pro řádek a fold.
    """
    return {
        name: str(path)
        for name, path in experiment_row_paths(
            Path("<results>/experiment"), "{row}", "{fold}"
        ).items()
    }


def ner_models(path: str) -> list[str]:
    """Přečte klíče předtrénovaných modelů pro wildcardy workflow.

    Returns:
        Názvy modelů v pořadí konfigurace.
    """
    return list(load_ner_config(Path(path)).models)


def normalization_rows(matrix: str) -> list[str]:
    """Seřadí stupně s ablací variant od žádné po plnou normalizaci.

    Returns:
        Řádky NONORM, NOVARIANTS a hlavní řádek každého dotčeného stupně.
    """
    rows = _english(matrix)
    axes = [
        (row.stage, row.text_form)
        for row in rows
        if row.ablation is Ablation.NOVARIANTS
    ]
    by_axis = {(row.stage, row.text_form, row.ablation): row.id for row in rows}
    return [
        by_axis[stage, text_form, ablation]
        for stage, text_form in axes
        for ablation in (Ablation.NONORM, Ablation.NOVARIANTS, None)
    ]


def error_analysis_rows(matrix: str) -> list[str]:
    """Vybere anglické hlavní modely a ablace přepisu variant podle deklarace.

    Returns:
        Hlavní řádky, chybějící reference ablací a řádky NOVARIANTS.
    """
    rows = _english(matrix)
    variants = [row for row in rows if row.ablation is Ablation.NOVARIANTS]
    axes = {(row.stage, row.text_form) for row in variants}
    references = [
        row.id
        for row in rows
        if row.ablation is None and (row.stage, row.text_form) in axes
    ]
    return list(
        dict.fromkeys([
            *compared_rows(matrix),
            *references,
            *(row.id for row in variants),
        ])
    )
