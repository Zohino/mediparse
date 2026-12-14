"""Načtení striktního JSON configu ladění stupně."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mediparse.domain.stage_refinement import RefinementConfig
from mediparse.domain.stage_tuning import StageTuningConfig
from mediparse.domain.transformer_pilot import TransformerPilotConfig
from mediparse.infrastructure.input_file import parse_config_file

if TYPE_CHECKING:
    from pathlib import Path


def load_stage_config(path: Path) -> StageTuningConfig:
    """Přečte a ověří config CASH stupně.

    Returns:
        Striktně validovaný config.
    """
    return parse_config_file(path, StageTuningConfig.model_validate_json)


def load_refinement_config(path: Path) -> RefinementConfig:
    """Přečte společné podmínky doladění.

    Returns:
        Striktně validovaný config doladění.
    """
    return parse_config_file(path, RefinementConfig.model_validate_json)


def load_pilot_config(path: Path) -> TransformerPilotConfig:
    """Přečte podmínky pilotu transformeru.

    Returns:
        Striktně validovaný config.
    """
    return parse_config_file(path, TransformerPilotConfig.model_validate_json)
