"""Načtení připnutých modelů označování a manifestu nálezů."""

from pathlib import Path

from mediparse.domain.model_mentions import NerConfig
from mediparse.infrastructure.input_file import parse_config_file

NER_MODELS_PATH = Path("config/ner_models.json")


def load_ner_config(path: Path) -> NerConfig:
    """Načte striktní nastavení modelů.

    Returns:
        Ověřená konfigurace.
    """
    return parse_config_file(path, NerConfig.model_validate_json)
