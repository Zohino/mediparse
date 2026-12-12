"""Načtení manifestu ověřeného českého korpusu."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mediparse.domain.translation_manifest import TranslationCorpusManifest
from mediparse.infrastructure.input_file import parse_file

if TYPE_CHECKING:
    from pathlib import Path


def load_translation_corpus_manifest(path: Path) -> TranslationCorpusManifest:
    """Načte striktní manifest překladu.

    Returns:
        Ověřený manifest českého korpusu.
    """
    return parse_file(path, TranslationCorpusManifest.model_validate_json)
