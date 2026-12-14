"""Načtení kategorií a výběru entit extrakce z JSON."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from mediparse.domain.extraction_scope import EntitySelection, ExtractionCategories
from mediparse.infrastructure.input_file import parse_file, reject_duplicate_keys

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

    def parse(text: str) -> ExtractionCategories:
        categories = ExtractionCategories.model_validate_json(
            text, context={"sections": frozenset(lexicon.sections)}
        )
        reject_duplicate_keys(text)
        return categories

    return parse_file(path, parse)


def load_entity_selection(path: Path) -> EntitySelection:
    """Načte pravidlo a explicitní výběr entit.

    Returns:
        Validovaný výběr entit.
    """

    def parse(text: str) -> EntitySelection:
        selection = EntitySelection.model_validate_json(text)
        reject_duplicate_keys(text)
        return selection

    return parse_file(path, parse)
