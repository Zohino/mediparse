"""Otisky kódu a vstupů pravidel pro parsování workflow Snakemake."""

from __future__ import annotations

from pathlib import Path

import mediparse
from mediparse.domain.language import Language
from mediparse.entrypoints.stage_paths import (
    refinement_manifest_path,
    stage_config_path,
)
from mediparse.infrastructure.code_fingerprint import code_fingerprint as fingerprint
from mediparse.infrastructure.file_digest import file_sha256
from mediparse.infrastructure.matrix_manifest import load_matrix
from mediparse.infrastructure.morphodita_model import CZECH_TAGGER
from mediparse.infrastructure.split_config import load_split_config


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


def experiment_folds(split: str) -> list[int]:
    """Přečte všechny foldy experimentu.

    Returns:
        Pořadová čísla foldů.
    """
    return list(range(load_split_config(Path(split)).folds))


def row_stage_inputs(stage: str) -> dict[str, str]:
    """Odvodí souborové vstupy stupně řádku.

    Returns:
        Config stupně a veřejný manifest doladění.
    """
    # Doladění je mimo DAG; i syntetika používá veřejné hyperparametry z MIMIC.
    return {
        "stage": str(stage_config_path(stage)),
        "refinement": str(refinement_manifest_path(stage, Path("results"))),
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
