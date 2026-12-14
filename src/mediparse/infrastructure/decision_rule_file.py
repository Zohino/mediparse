"""Načtení preregistrovaného rozhodovacího pravidla."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mediparse.domain.decision_rule import DecisionRule
from mediparse.infrastructure.input_file import parse_config_file

if TYPE_CHECKING:
    from pathlib import Path


def load_decision_rule(path: Path) -> DecisionRule:
    """Přečte a přísně validuje pravidlo z JSON.

    Returns:
        Validované pravidlo.
    """
    return parse_config_file(path, DecisionRule.model_validate_json)
