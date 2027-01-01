"""Deklarace řádků a foldů pro workflow."""

from mediparse.entrypoints.workflow_code import (
    experiment_folds,
    experiment_runs,
    row_declaration,
    row_device,
    row_gpus,
    row_stage_inputs,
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
    assert row_stage_inputs("networks", "en") == {
        "stage": "config/stage_networks.json",
        "refinement": "results/refinement/networks_manifest.json",
    }


def test_row_declaration() -> None:
    """Deklarace řádku obsahuje rozpočet a rozliší ablace."""
    main = row_declaration("config/matrix.json", "en-classical")
    strip = row_declaration("config/matrix.json", "en-classical-strip")
    assert main == {
        "id": "en-classical",
        "language": "en",
        "stage": "classical",
        "ablation": None,
        "tuning_trials": 20,
    }
    assert strip == main | {"id": "en-classical-strip", "ablation": "strip"}


def test_row_gpus() -> None:
    """Syntetický režim spouští vítěznou síť na CPU."""
    assert row_gpus("networks", "en", "config/training_synthetic.json") == 0


def test_row_device() -> None:
    """Zařízení sítě určuje režim, klasika zůstává na CPU."""
    assert row_device("networks", "en", "config/training.json") == "cuda"
    assert row_device("networks", "en", "config/training_synthetic.json") == "cpu"
    assert row_device("classical", "en", "config/training.json") == "cpu"
    assert row_gpus("networks", "en", "config/training.json") == 1
