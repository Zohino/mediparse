"""Konstruovaný text a ruční orákulum řádku entit S76."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Final

from mediparse.domain.model_mentions import MentionManifest
from mediparse.entrypoints.entity_extraction import EntityExtractionPaths
from mediparse.infrastructure.file_digest import file_sha256
from mediparse.infrastructure.json_file import JsonModelFile
from mediparse.infrastructure.note_mentions_table import ParquetNoteMentions
from mediparse.infrastructure.note_texts_parquet import NoteTextTable
from tests.mention_support import ENVIRONMENT, MODEL, SENTENCES
from tests.support import (
    REPOSITORY_ASSERTION_RULES,
    REPOSITORY_DIAGNOSIS_CANDIDATES,
    REPOSITORY_ENTITY_SELECTION,
    REPOSITORY_EXTRACTION_CATEGORIES,
    REPOSITORY_EXTRACTION_TERMS,
    REPOSITORY_SECTION_HEADERS,
)

if TYPE_CHECKING:
    from pathlib import Path

    from mediparse.domain.model_mentions import NoteMentions

TEXT: Final = """Allergies:
aspirin

Attending: ___

History of Present Illness:
Patient with diabetes. No pneumonia. Possible atrial fibrillation. Possible COPD.

Family History:
Father had sepsis.

Medications on Admission:
1. aspirin
2. magnesium citrate

Brief Hospital Course:
COPD was treated. Sepsis resolved with antibiotics. Return for chest pain. He received heparin and magnesium citrate. He was intubated. Possible diabetes. No COPD.
"""
EXPECTED: Final = [
    ("allergies", "drugs", "aspirin", "affirmed", True),
    ("diagnoses", "diagnoses", "atrial_fibrillation", "uncertain", True),
    ("diagnoses", "diagnoses", "copd", "affirmed", True),
    ("diagnoses", "diagnoses", "diabetes", "affirmed", True),
    ("diagnoses", "diagnoses", "sepsis", "affirmed", False),
    ("home_medications", "drugs", "aspirin", "affirmed", True),
    ("home_medications", "drugs", "magnesium citrate", "affirmed", True),
    ("hospital_medications", "drugs", "heparin", "affirmed", True),
    ("hospital_medications", "drugs", "magnesium citrate", "affirmed", False),
    ("procedures", "procedures", "216", "affirmed", True),
]

NOTES: Final = [
    ("synthetic-note-a", TEXT),
    ("synthetic-note-b", "No pneumonia."),
    ("synthetic-note-c", "Possible COPD."),
    ("synthetic-note-d", "COPD."),
]
SLOTS: Final = [("synthetic-note-a", *row) for row in EXPECTED] + [
    ("synthetic-note-c", "diagnoses", "diagnoses", "copd", "uncertain", True),
    ("synthetic-note-d", "diagnoses", "diagnoses", "copd", "affirmed", True),
]


def extraction_paths(root: Path) -> EntityExtractionPaths:
    """Sestaví cesty konstruované kohorty a configů extrakce z repa.

    Returns:
        Cesty vstupů a výstupů extrakce v testovacím adresáři.
    """
    return EntityExtractionPaths(
        cohort=root / "cohort.parquet",
        terms=REPOSITORY_EXTRACTION_TERMS,
        candidates=REPOSITORY_DIAGNOSIS_CANDIDATES,
        lexicon=REPOSITORY_SECTION_HEADERS,
        categories=REPOSITORY_EXTRACTION_CATEGORIES,
        selection=REPOSITORY_ENTITY_SELECTION,
        assertion=REPOSITORY_ASSERTION_RULES,
        slots=root / "slots.parquet",
        manifest=root / "manifest.json",
    )


def model_paths(
    root: Path, texts: list[tuple[str, str]], tagged: list[NoteMentions]
) -> EntityExtractionPaths:
    """Zapíše konstruovanou kohortu a nálezy s odpovídajícím manifestem.

    Returns:
        Cesty vstupů a výstupů modelové extrakce.
    """
    paths = replace(
        extraction_paths(root),
        mentions=root / "mentions.parquet",
        mentions_manifest=root / "mentions.json",
    )
    assert paths.mentions is not None
    assert paths.mentions_manifest is not None
    NoteTextTable(paths.cohort).write(texts)
    ParquetNoteMentions(paths.mentions).write(tagged)
    JsonModelFile(paths.mentions_manifest).write(
        MentionManifest(
            mentions_sha256=file_sha256(paths.mentions),
            cohort_sha256=file_sha256(paths.cohort),
            config_sha256="0" * 64,
            model=MODEL,
            sentences=SENTENCES,
            environment=ENVIRONMENT,
            notes=len(texts),
            shards=1,
            counts={},
        )
    )
    return paths
