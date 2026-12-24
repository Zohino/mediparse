"""Načtení plánu převzorkování."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mediparse.domain.bootstrap import BootstrapPlan
from mediparse.infrastructure.input_file import parse_config_file

if TYPE_CHECKING:
    from pathlib import Path


def load_bootstrap_plan(path: Path) -> BootstrapPlan:
    """Přečte a přísně validuje plán převzorkování z JSON.

    Returns:
        Validovaný plán převzorkování.
    """
    return parse_config_file(path, BootstrapPlan.model_validate_json)
