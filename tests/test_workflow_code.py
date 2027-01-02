"""Deklarace řádků a foldů pro workflow."""

from __future__ import annotations

import hashlib
import json
import shutil
from typing import TYPE_CHECKING

import pytest

from mediparse.entrypoints.workflow_code import (
    compared_rows,
    error_analysis_rows,
    experiment_folds,
    experiment_runs,
    normalization_rows,
    row_declaration,
    row_device,
    row_gpus,
    row_stage_inputs,
)
from tests.support import MATRIX_ROWS, REPOSITORY

if TYPE_CHECKING:
    from pathlib import Path


def test_experiment_runs_and_folds() -> None:
    """Workflow zachová pořadí vítězů a všech pět foldů."""
    actual = experiment_runs("config/matrix.json")
    assert actual == MATRIX_ROWS
    assert list(actual) == list(MATRIX_ROWS)
    assert experiment_folds("config/split.json") == [0, 1, 2, 3, 4]


def test_row_stage_inputs() -> None:
    """Doladění je veřejný vstup ve stejném umístění v obou režimech."""
    assert row_stage_inputs("config/matrix.json", "en-networks") == {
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
        "text_form": "dictionary",
        "ablation": None,
        "tuning_trials": 20,
    }
    assert strip == main | {"id": "en-classical-strip", "ablation": "strip"}


def test_row_gpus() -> None:
    """Syntetický režim spouští vítěznou síť na CPU."""
    assert (
        row_gpus("config/matrix.json", "en-networks", "config/training_synthetic.json")
        == 0
    )


def test_row_device() -> None:
    """Zařízení sítě určuje režim, klasika zůstává na CPU."""
    assert (
        row_device("config/matrix.json", "en-networks", "config/training.json")
        == "cuda"
    )
    assert (
        row_device(
            "config/matrix.json", "en-networks", "config/training_synthetic.json"
        )
        == "cpu"
    )
    assert (
        row_device("config/matrix.json", "en-classical", "config/training.json")
        == "cpu"
    )
    assert row_gpus("config/matrix.json", "en-networks", "config/training.json") == 1


@pytest.mark.parametrize("difference", [0.01, -0.01])
@pytest.mark.parametrize("stage", ["networks", "classical"])
def test_compared_rows_pick_better_text_form(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, difference: float, stage: str
) -> None:
    """Výběr používá skóre doladění a ablace si zachovají slovníkovou referenci."""
    shutil.copytree(REPOSITORY / "config", tmp_path / "config")
    shutil.copytree(REPOSITORY / "results/refinement", tmp_path / "results/refinement")
    matrix = tmp_path / "config/matrix.json"
    body = json.loads(matrix.read_bytes())
    row = next(row for row in body["rows"] if row["id"] == f"en-{stage}")
    body["rows"].append(row | {"id": f"en-{stage}-original", "text_form": "original"})
    matrix.write_text(json.dumps(body), encoding="utf-8")
    manifest = json.loads(
        (tmp_path / f"results/refinement/{stage}_manifest.json").read_bytes()
    )
    manifest["best_macro_f1"] += difference
    manifest["refinement_config_sha256"] = hashlib.sha256(
        (REPOSITORY / "config/refinement.json").read_bytes()
    ).hexdigest()
    manifest["text_preprocessing"] = dict.fromkeys(
        manifest["text_preprocessing"], "none"
    )
    manifest["text_normalization"] = dict.fromkeys(manifest["text_normalization"], None)
    target = tmp_path / f"results/refinement/en-original/{stage}_manifest.json"
    target.parent.mkdir()
    target.write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    expected = ["en-classical", "en-embeddings", "en-networks"]
    if difference > 0:
        expected.remove(f"en-{stage}")
        expected.append(f"en-{stage}-original")
    assert compared_rows(str(matrix)) == expected
    assert normalization_rows(str(matrix)) == [
        "en-classical-nonorm",
        "en-classical-novariants",
        "en-classical",
    ]
    errors = error_analysis_rows(str(matrix))
    assert "en-classical" in errors
    assert errors[-1] == "en-classical-novariants"
    assert len(errors) == len(set(errors))


def test_repository_comparison_rows() -> None:
    """Dnešní matice zachová všechny tři veřejné výběry."""
    matrix = "config/matrix.json"
    assert compared_rows(matrix) == ["en-classical", "en-embeddings", "en-networks"]
    assert error_analysis_rows(matrix) == [
        "en-classical",
        "en-embeddings",
        "en-networks",
        "en-classical-novariants",
    ]
    assert normalization_rows(matrix) == [
        "en-classical-nonorm",
        "en-classical-novariants",
        "en-classical",
    ]
