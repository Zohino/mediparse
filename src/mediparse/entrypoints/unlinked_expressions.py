"""Vstupní bod četností výrazů modelu mimo slovník."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from mediparse.application.entity_extraction import LinkedModelMentions
from mediparse.application.unlinked_expressions import UnlinkedExpressionsRun
from mediparse.domain.gazetteer_search import GazetteerSearch
from mediparse.domain.note_slots import SlotManifest
from mediparse.entrypoints.cli import configure_logging, refusing_invalid_input
from mediparse.entrypoints.entity_extraction import EXTRACTION_PACKAGES, tagged_mentions
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.infrastructure.data_access_guard import check_inputs_access
from mediparse.infrastructure.file_digest import FileArtifact, LoadedFile
from mediparse.infrastructure.gazetteer_file import load_gazetteer
from mediparse.infrastructure.input_file import parse_config_file
from mediparse.infrastructure.json_file import JsonModelFile
from mediparse.infrastructure.note_mentions_table import ParquetNoteMentions
from mediparse.infrastructure.note_texts_parquet import ParquetNoteTexts
from mediparse.infrastructure.package_versions import InstalledEnvironment
from mediparse.infrastructure.source_revision import revision_source
from mediparse.infrastructure.unlinked_expressions_table import (
    ParquetUnlinkedExpressions,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from mediparse.domain.environment import SourceRevision


@dataclass(frozen=True, kw_only=True)
class UnlinkedExpressionsPaths:
    """Vstupy a oddělené soukromé a veřejné výstupy četností."""

    cohort: Path
    mentions: Path
    mentions_manifest: Path
    slots_manifest: Path
    terms: Path
    candidates: Path
    all_expressions: Path
    expressions: Path
    manifest: Path


def main(*, paths: UnlinkedExpressionsPaths, log: Path) -> ExitCode:
    """Nastaví log a spustí počítání výrazů.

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
    paths: UnlinkedExpressionsPaths,
    environ: Mapping[str, str],
    revision: Callable[[], SourceRevision],
) -> ExitCode:
    """Ověří přístup k datům a složí počítání bez pravidel aserce.

    Returns:
        OK po zápisu; REFUSED pro neplatný vstup.
    """
    check_inputs_access(environ, (paths.cohort, paths.mentions))
    UnlinkedExpressionsRun(
        source=LinkedModelMentions(
            ParquetNoteTexts(paths.cohort),
            ParquetNoteMentions(paths.mentions),
            GazetteerSearch(load_gazetteer(paths.terms, paths.candidates)),
        ),
        tagged=tagged_mentions(paths.mentions, paths.mentions_manifest),
        slots=LoadedFile(
            paths.slots_manifest,
            lambda path: parse_config_file(path, SlotManifest.model_validate_json),
        ),
        cohort=FileArtifact(paths.cohort),
        configs={
            key: FileArtifact(getattr(paths, key)) for key in ("terms", "candidates")
        },
        environment=InstalledEnvironment(EXTRACTION_PACKAGES, revision),
        all_sink=ParquetUnlinkedExpressions(paths.all_expressions),
        public_sink=ParquetUnlinkedExpressions(paths.expressions),
        manifest=JsonModelFile(paths.manifest),
    ).run()
    return ExitCode.OK
