"""Vstupní bod měření nesouladu entit textu a tabulky."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

from mediparse.application.text_table_gap import TextTableGapRun
from mediparse.domain.extraction_reference import ReferenceManifest
from mediparse.domain.note_slots import SlotManifest
from mediparse.entrypoints.cli import configure_logging, refusing_invalid_input
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.infrastructure.data_access_guard import check_inputs_access
from mediparse.infrastructure.duckdb_shared_entities import DuckDbSharedEntities
from mediparse.infrastructure.extraction_config import (
    load_entity_selection,
    load_extraction_categories,
)
from mediparse.infrastructure.file_digest import FileArtifact, LoadedFile
from mediparse.infrastructure.input_file import parse_file
from mediparse.infrastructure.json_file import JsonModelFile
from mediparse.infrastructure.package_versions import InstalledEnvironment
from mediparse.infrastructure.section_lexicon_config import load_section_lexicon
from mediparse.infrastructure.source_revision import revision_source

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from mediparse.domain.environment import SourceRevision


@dataclass(frozen=True, kw_only=True)
class TextTableGapPaths:
    """Cesty obou tabulek, jejich manifestů, configů a veřejného výstupu."""

    slots: Path
    reference: Path
    slots_manifest: Path
    reference_manifest: Path
    lexicon: Path
    categories: Path
    selection: Path
    manifest: Path


def main(*, paths: TextTableGapPaths, log: Path) -> ExitCode:
    """Nastaví log a spustí měření.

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
    paths: TextTableGapPaths,
    environ: Mapping[str, str],
    revision: Callable[[], SourceRevision],
) -> ExitCode:
    """Ověří přístup k tabulkám a složí adaptéry měření.

    Returns:
        OK po zápisu; REFUSED pro neplatný vstup.
    """
    check_inputs_access(environ, (paths.slots, paths.reference))
    lexicon = load_section_lexicon(paths.lexicon)
    TextTableGapRun(
        slots=FileArtifact(paths.slots),
        reference=FileArtifact(paths.reference),
        slots_manifest=LoadedFile(
            paths.slots_manifest,
            partial(parse_file, parse=SlotManifest.model_validate_json),
        ),
        reference_manifest=LoadedFile(
            paths.reference_manifest,
            partial(parse_file, parse=ReferenceManifest.model_validate_json),
        ),
        lexicon=FileArtifact(paths.lexicon),
        categories=LoadedFile(
            paths.categories, partial(load_extraction_categories, lexicon=lexicon)
        ),
        selection=LoadedFile(paths.selection, load_entity_selection),
        shared=DuckDbSharedEntities(paths.slots, paths.reference),
        environment=InstalledEnvironment(
            ("python", "duckdb", "pyarrow", "pydantic"), revision
        ),
        manifest=JsonModelFile(paths.manifest),
    ).run()
    return ExitCode.OK
