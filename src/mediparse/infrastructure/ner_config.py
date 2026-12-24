"""Načtení připnutých modelů označování a manifestu nálezů."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mediparse.domain.model_mentions import NerConfig
from mediparse.infrastructure.input_file import parse_config_file

if TYPE_CHECKING:
    from pathlib import Path


def load_ner_config(path: Path) -> NerConfig:
    """Načte striktní nastavení modelů.

    Returns:
        Ověřená konfigurace.
    """
    return parse_config_file(path, NerConfig.model_validate_json)
