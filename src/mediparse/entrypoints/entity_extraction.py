"""Vstupní bod extrakce entit z anglické kohorty."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from mediparse.application.entity_extraction import EntityExtractionRun
from mediparse.domain.gazetteer_search import GazetteerSearch
from mediparse.domain.note_slots import SlotRules
from mediparse.entrypoints.cli import configure_logging, refusing_invalid_input
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.infrastructure.assertion_rules_file import load_assertion_rules
from mediparse.infrastructure.data_access_guard import check_inputs_access
from mediparse.infrastructure.extraction_config import (
    load_entity_selection,
    load_extraction_categories,
)
from mediparse.infrastructure.file_digest import FileArtifact
from mediparse.infrastructure.gazetteer_file import load_gazetteer
from mediparse.infrastructure.json_file import JsonModelFile
from mediparse.infrastructure.note_slots_table import ParquetNoteSlots
from mediparse.infrastructure.note_texts_parquet import ParquetNoteTexts
from mediparse.infrastructure.package_versions import InstalledEnvironment
from mediparse.infrastructure.section_lexicon_config import load_section_lexicon
from mediparse.infrastructure.source_revision import revision_source

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from mediparse.domain.environment import SourceRevision


@dataclass(frozen=True, kw_only=True)
class EntityExtractionPaths:
    """Cesty kohorty, šesti configů a obou výstupů."""

    cohort: Path
    terms: Path
    candidates: Path
    lexicon: Path
    categories: Path
    selection: Path
    assertion: Path
    slots: Path
    manifest: Path


def main(*, paths: EntityExtractionPaths, log: Path) -> ExitCode:
    """Nastaví log a spustí extrakci.

    Returns:
        Návratový kód kroku.
    """
    configure_logging(log)
    return run(
        paths=paths,
        environ=os.environ,
        revision=revision_source(os.environ, Path.cwd()),
    )


@refusing_invalid_input
def run(
    *,
    paths: EntityExtractionPaths,
    environ: Mapping[str, str],
    revision: Callable[[], SourceRevision],
) -> ExitCode:
    """Ověří přístup k datům a složí pravidla i adaptéry.

    Returns:
        OK po zápisu; REFUSED pro neplatný vstup.
    """
    check_inputs_access(environ, (paths.cohort,))
    gazetteer = load_gazetteer(paths.terms, paths.candidates)
    lexicon = load_section_lexicon(paths.lexicon)
    EntityExtractionRun(
        rules=SlotRules(
            gazetteer=gazetteer,
            lexicon=lexicon,
            categories=load_extraction_categories(paths.categories, lexicon),
            selection=load_entity_selection(paths.selection),
            assertion=load_assertion_rules(paths.assertion),
        ),
        finder=GazetteerSearch(gazetteer),
        texts=ParquetNoteTexts(paths.cohort),
        configs={
            "terms": FileArtifact(paths.terms),
            "candidates": FileArtifact(paths.candidates),
            "lexicon": FileArtifact(paths.lexicon),
            "categories": FileArtifact(paths.categories),
            "selection": FileArtifact(paths.selection),
            "assertion": FileArtifact(paths.assertion),
        },
        cohort=FileArtifact(paths.cohort),
        environment=InstalledEnvironment(("python", "pyarrow", "pydantic"), revision),
        sink=ParquetNoteSlots(paths.slots),
        slots=FileArtifact(paths.slots),
        manifest=JsonModelFile(paths.manifest),
    ).run()
    return ExitCode.OK
