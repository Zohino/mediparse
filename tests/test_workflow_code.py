"""Deklarace řádků a foldů pro workflow."""

from mediparse.entrypoints.workflow_code import (
    experiment_folds,
    experiment_runs,
    row_declaration,
    row_stage_inputs,
)


def test_experiment_runs_and_folds() -> None:
    """Workflow zachová pořadí vítězů a všech pět foldů."""
    expected = {
        "en-classical": "classical",
        "en-classical-strip": "classical",
        "en-classical-nonorm": "classical",
        "en-classical-novariants": "classical",
        "en-embeddings": "embeddings",
        "en-networks": "networks",
    }
    actual = experiment_runs("config/matrix.json")
    assert actual == expected
    assert list(actual) == list(expected)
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
