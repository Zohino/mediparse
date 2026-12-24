"""Vstupní bod měření extrakce pohlaví z preambule."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from mediparse.application.sex_extraction import SexExtractionRun
from mediparse.entrypoints.cli import configure_logging, refusing_invalid_input
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.infrastructure.data_access_guard import check_inputs_access
from mediparse.infrastructure.file_digest import FileArtifact, LoadedFile
from mediparse.infrastructure.json_file import JsonModelFile
from mediparse.infrastructure.note_table import ParquetNoteTable
from mediparse.infrastructure.package_versions import InstalledEnvironment
from mediparse.infrastructure.patient_sexes import ParquetPatientSexes
from mediparse.infrastructure.section_lexicon_config import load_section_lexicon
from mediparse.infrastructure.source_revision import revision_source
from mediparse.infrastructure.table_provenance import VerifiedTables

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from mediparse.domain.environment import SourceRevision


@dataclass(frozen=True, kw_only=True)
class SexExtractionPaths:
    """Cesty kohorty, pacientů, lexikonu a souhrnu extrakce."""

    cohort: Path
    patients: Path
    lexicon: Path
    manifest: Path


def main(*, paths: SexExtractionPaths, log: Path) -> ExitCode:
    """Nastaví log kroku a spustí extrakci pohlaví.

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
    paths: SexExtractionPaths,
    environ: Mapping[str, str],
    revision: Callable[[], SourceRevision],
) -> ExitCode:
    """Ověří stráž dat a složí use case extrakce pohlaví.

    Returns:
        OK po zápisu; REFUSED pro chybějící nebo neplatné vstupy.
    """
    check_inputs_access(environ, (paths.cohort, paths.patients))
    SexExtractionRun(
        lexicon=LoadedFile(paths.lexicon, load_section_lexicon),
        notes=ParquetNoteTable(paths.cohort),
        patients=ParquetPatientSexes(paths.patients),
        cohort=FileArtifact(paths.cohort),
        tables=VerifiedTables({"patients": paths.patients}),
        environment=InstalledEnvironment(("python", "pyarrow", "pydantic"), revision),
        manifest=JsonModelFile(paths.manifest),
    ).run()
    return ExitCode.OK
