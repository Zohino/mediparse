"""Načtení kategorií a výběru entit extrakce z JSON."""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

from mediparse.domain.extraction_scope import EntitySelection, ExtractionCategories
from mediparse.infrastructure.input_file import parse_config_file

if TYPE_CHECKING:
    from mediparse.domain.section_headers import SectionLexicon

EXTRACTION_CATEGORIES_PATH = Path("config/extraction_categories.json")
ENTITY_SELECTION_PATH = Path("config/extraction_entities.json")


def load_extraction_categories(
    path: Path, lexicon: SectionLexicon
) -> ExtractionCategories:
    """Načte kategorie s validací oddílů proti lexikonu.

    Returns:
        Validované kategorie výstupu.
    """
    return parse_config_file(
        path,
        partial(
            ExtractionCategories.model_validate_json,
            context={"sections": frozenset(lexicon.sections)},
        ),
    )


def load_entity_selection(path: Path) -> EntitySelection:
    """Načte pravidlo a explicitní výběr entit.

    Returns:
        Validovaný výběr entit.
    """
    return parse_config_file(path, EntitySelection.model_validate_json)
