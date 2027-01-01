"""Načtení plánu kalibrace."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mediparse.domain.calibration import CalibrationPlan
from mediparse.infrastructure.input_file import parse_config_file

if TYPE_CHECKING:
    from pathlib import Path


def load_calibration_plan(path: Path) -> CalibrationPlan:
    """Přečte a přísně validuje plán kalibrace z JSON.

    Returns:
        Validovaný plán kalibrace.
    """
    return parse_config_file(path, CalibrationPlan.model_validate_json)
