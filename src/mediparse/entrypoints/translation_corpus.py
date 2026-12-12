"""Krok Snakemake: provenance českého korpusu; nad MIMIC spouští jen uživatel.

Spuštění: pixi run --frozen snakemake --config mode=mimic results/translation/cohort.json
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

from mediparse.application.translation_corpus import TranslationCorpusProvenance
from mediparse.entrypoints.cli import configure_logging, refusing_invalid_input
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.infrastructure.collected_translation_workdir import (
    CollectedTranslationWorkdir,
)
from mediparse.infrastructure.data_access_guard import check_inputs_access
from mediparse.infrastructure.file_digest import FileArtifact
from mediparse.infrastructure.json_file import JsonModelFile
from mediparse.infrastructure.note_table import ParquetNoteTable
from mediparse.infrastructure.package_versions import InstalledEnvironment
from mediparse.infrastructure.source_revision import revision_source
from mediparse.infrastructure.translation_workdir import REQUESTS_NAME

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from mediparse.domain.environment import SourceRevision

PACKAGES: Final = ("python", "pyarrow", "pydantic")


@dataclass(frozen=True, kw_only=True)
class TranslationCorpusPaths:
    """Cesty plánu, korpusů a veřejného manifestu."""

    workdir: Path
    source: Path
    target: Path
    out: Path


def main(*, paths: TranslationCorpusPaths, log: Path) -> ExitCode:
    """Nastaví log kroku a předá cesty ověření.

    Returns:
        Návratový kód ověření korpusu.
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
    paths: TranslationCorpusPaths,
    environ: Mapping[str, str],
    revision: Callable[[], SourceRevision],
) -> ExitCode:
    """Ověří přístup a korpus, pak zapíše veřejný agregát s provenancí.

    Returns:
        OK po zápisu, REFUSED pro neplatný korpus či zakázaný přístup.
    """
    check_inputs_access(
        environ, [paths.workdir / REQUESTS_NAME, paths.source, paths.target]
    )
    TranslationCorpusProvenance(
        plan=CollectedTranslationWorkdir(paths.workdir),
        english=ParquetNoteTable(paths.source),
        czech=ParquetNoteTable(paths.target),
        source=FileArtifact(paths.source),
        corpus=FileArtifact(paths.target),
        environment=InstalledEnvironment(PACKAGES, revision),
        manifest=JsonModelFile(paths.out),
    ).run()
    return ExitCode.OK
