"""Načtení modelu ceny elektřiny."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mediparse.domain.total_cost import CostModel
from mediparse.infrastructure.input_file import parse_config_file

if TYPE_CHECKING:
    from pathlib import Path


def load_cost_model(path: Path) -> CostModel:
    """Přečte a přísně validuje model ceny z JSON.

    Returns:
        Validované model ceny.
    """
    return parse_config_file(path, CostModel.model_validate_json)
