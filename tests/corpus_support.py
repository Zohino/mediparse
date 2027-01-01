"""Syntetická provenance lemmat pro modelové testy."""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

from mediparse.domain.lemmatization import LemmatizationManifest
from mediparse.infrastructure.json_file import write_model
from mediparse.infrastructure.note_table import ParquetNoteTable
from tests.manifest_support import training_manifest

if TYPE_CHECKING:
    from pathlib import Path

    from mediparse.domain.language import Language


def write_lemma_manifest(
    path: Path, cohort: Path, lemmas: Path, language: Language
) -> None:
    """Zapíše manifest ze skutečných bajtů syntetické kohorty a lemmat."""
    write_model(
        path,
        LemmatizationManifest(
            language=language,
            source_sha256=hashlib.sha256(cohort.read_bytes()).hexdigest(),
            corpus_sha256=hashlib.sha256(lemmas.read_bytes()).hexdigest(),
            model="synthetic",
            model_revision="synthetic",
            notes=ParquetNoteTable(lemmas).count(),
            shards=1,
            environment=training_manifest().environment,
        ),
    )
