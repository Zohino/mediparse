"""Načtení nastavení tréninku modelu z JSON souboru."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mediparse.domain.training import TrainingSettings
from mediparse.infrastructure.input_file import parse_config_file

if TYPE_CHECKING:
    from pathlib import Path


def load_training_settings(path: Path) -> TrainingSettings:
    """Přečte JSON nastavení a předá ho validaci.

    Returns:
        Nastavení, které prošlo schématem.
    """
    return parse_config_file(path, TrainingSettings.model_validate_json)
