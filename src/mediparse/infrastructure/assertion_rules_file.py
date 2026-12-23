"""Načítání vědecké konfigurace asertace."""

from pathlib import Path

from mediparse.domain.assertion import AssertionRules
from mediparse.infrastructure.input_file import parse_config_file

ASSERTION_RULES_PATH = Path("config/assertion_rules.json")


def load_assertion_rules(path: Path) -> AssertionRules:
    """Načte a validuje pravidla asertace.

    Returns:
        Pravidla s jednoznačnými rolemi normalizovaných frází.
    """
    return parse_config_file(path, AssertionRules.model_validate_json)
