"""Načtení configu splitu z JSON souboru."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mediparse.domain.split import SplitConfig
from mediparse.infrastructure.input_file import parse_config_file

if TYPE_CHECKING:
    from pathlib import Path


def load_split_config(path: Path) -> SplitConfig:
    """Přečte JSON config a předá ho validaci.

    Returns:
        Config, který prošel schématem.
    """
    return parse_config_file(path, SplitConfig.model_validate_json)
