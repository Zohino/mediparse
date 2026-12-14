"""Načtení lexikonu sekcí z JSON souboru."""

from __future__ import annotations

from pathlib import Path

from mediparse.domain.section_headers import SectionLexicon
from mediparse.infrastructure.input_file import parse_config_file

SECTION_LEXICON_PATH = Path("config/section_headers.json")


def load_section_lexicon(path: Path) -> SectionLexicon:
    """Přečte JSON lexikon a předá ho validaci.

    Returns:
        Lexikon, který prošel schématem.
    """
    return parse_config_file(path, SectionLexicon.model_validate_json)
