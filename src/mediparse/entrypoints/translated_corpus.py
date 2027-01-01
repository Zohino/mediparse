"""Sdílené složení kontroly provenance českého překladu."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mediparse.application.translated_corpus_lineage import TranslatedCorpusLineage
from mediparse.domain.language import Language
from mediparse.infrastructure.file_digest import FileArtifact, LoadedFile
from mediparse.infrastructure.synthetic_marker import MarkerFile
from mediparse.infrastructure.translation_corpus_manifest import (
    load_translation_corpus_manifest,
)

if TYPE_CHECKING:
    from pathlib import Path


def verify_translation(
    cohort: Path, translation: Path | None, language: Language
) -> None:
    """Ověří provenanci překladu před čtením českého korpusu."""
    if language is Language.CS:
        TranslatedCorpusLineage(
            manifest=LoadedFile(translation, load_translation_corpus_manifest)
            if translation is not None
            else None,
            corpus=FileArtifact(cohort),
            origin=MarkerFile(cohort.parent),
        ).run()
