"""Deklarace řádků a foldů pro workflow."""

import pytest

from mediparse.entrypoints.workflow_code import (
    experiment_folds,
    experiment_runs,
    row_declaration,
    row_gpus,
    row_stage_inputs,
    row_threads,
)
from tests.support import MATRIX_ROWS


def test_experiment_runs_and_folds() -> None:
    """Workflow zachová pořadí vítězů a všech pět foldů."""
    actual = experiment_runs("config/matrix.json")
    assert actual == MATRIX_ROWS
    assert list(actual) == list(MATRIX_ROWS)
    assert experiment_folds("config/split.json") == [0, 1, 2, 3, 4]


def test_row_stage_inputs() -> None:
    """Doladění je veřejný vstup ve stejném umístění v obou režimech."""
    assert row_stage_inputs("networks") == {
        "stage": "config/stage_networks.json",
        "refinement": "results/refinement/networks_manifest.json",
    }


def test_row_declaration() -> None:
    """Deklarace řádku obsahuje rozpočet a rozliší ablace."""
    main = row_declaration("config/matrix.json", "en-classical")
    strip = row_declaration("config/matrix.json", "en-classical-strip")
    assert main == {
        "id": "en-classical",
        "stage": "classical",
        "ablation": None,
        "tuning_trials": 20,
    }
    assert strip == main | {"id": "en-classical-strip", "ablation": "strip"}


@pytest.mark.parametrize(
    ("stage", "expected"), [("embeddings", 16), ("classical", 1), ("networks", 1)]
)
def test_row_threads(stage: str, expected: int) -> None:
    """Vítězové plánují vlákna podle použitých reprezentací a rodin."""
    assert row_threads(stage) == expected


@pytest.mark.parametrize(
    ("stage", "settings", "expected"),
    [
        ("networks", "config/training.json", 1),
        ("networks", "config/training_synthetic.json", 0),
        ("embeddings", "config/training.json", 0),
        ("classical", "config/training.json", 0),
    ],
)
def test_row_gpus(stage: str, settings: str, expected: int) -> None:
    """GPU vyžaduje jen vítězná síť v režimu CUDA."""
    assert row_gpus(stage, settings) == expected
