"""Nastavení tréninku a odvození configu z vítěze matice."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

import pytest

from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.language import Language
from mediparse.domain.matrix import Ablation, MatrixRow
from mediparse.domain.model_input import TextForm, TextPreprocessing
from mediparse.domain.training import TrainingConfig
from mediparse.infrastructure.training_config import load_training_settings
from tests.model_support import CLASSICAL_WINNER_PARAMS
from tests.support import REPOSITORY


@pytest.mark.parametrize(
    ("filename", "parts", "device", "data"),
    [
        ("training.json", 10, "cuda", "same"),
        ("training_synthetic.json", 3, "cpu", "foreign"),
    ],
)
def test_repository_settings_load(
    filename: str, parts: int, device: str, data: str
) -> None:
    """MIMIC validuje na desetině, syntetika na třetině bez GPU."""
    settings = load_training_settings(REPOSITORY / "config" / filename)
    assert settings.model_dump() == {
        "seed": 0,
        "validation_parts": parts,
        "network_device": device,
        "refinement_data": data,
    }


def test_for_row_derives_row_config() -> None:
    """Ablace přebírá parametry vítěze i provozní nastavení a mění jen vstup."""
    settings = load_training_settings(REPOSITORY / "config/training.json")
    config = TrainingConfig.for_row(
        MatrixRow(
            id="en-classical-nonorm",
            language=Language.EN,
            stage="classical",
            text_form=TextForm.DICTIONARY,
            ablation=Ablation.NONORM,
        ),
        fold=2,
        settings=settings,
        parameters=CLASSICAL_WINNER_PARAMS,
        tuned=TextPreprocessing.DICTIONARY,
    )
    assert (config.row_id, config.fold, config.seed, config.validation_parts) == (
        "en-classical-nonorm",
        2,
        0,
        10,
    )
    assert config.input.model_dump(mode="json") == {
        "strip_diagnostic_sections": False,
        "text_preprocessing": "none",
        "lemmatized": False,
    }


def test_missing_file_is_invalid_input(tmp_path: Path) -> None:
    """Chybějící nastavení je doménová chyba."""
    with pytest.raises(InvalidInputError, match="neexistuje"):
        load_training_settings(tmp_path / "missing.json")


def test_wrong_schema_is_invalid_input(tmp_path: Path) -> None:
    """Nastavení odmítne chybějící povinná pole."""
    path = tmp_path / "config.json"
    path.write_text('{"row_id": "row"}', encoding="utf-8")
    with pytest.raises(InvalidInputError, match="neodpovídá schématu"):
        load_training_settings(path)


def test_extra_setting_is_invalid_input(tmp_path: Path) -> None:
    """Úplné platné nastavení s polem navíc nesmí pole tiše ignorovat."""
    path = tmp_path / "settings.json"
    path.write_text(
        json.dumps({
            "seed": 0,
            "validation_parts": 3,
            "network_device": "cpu",
            "refinement_data": "foreign",
            "parameters": {},
        }),
        encoding="utf-8",
    )
    with pytest.raises(InvalidInputError, match="neodpovídá schématu"):
        load_training_settings(path)
