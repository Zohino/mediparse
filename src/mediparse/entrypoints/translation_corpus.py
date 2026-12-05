"""Provenance českého korpusu; nad MIMIC spouští jen uživatel.

Spuštění z kořene repa: pixi run --frozen mediparse-translation-corpus
Veřejný agregát se uloží do translation/cohort.json pod --results (results).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Final

import typer

from mediparse.application.translation_corpus import TranslationCorpusProvenance
from mediparse.entrypoints.cli import (
    ResultsOption,
    command,
    configure_logging,
    invoke,
    refusing_invalid_input,
)
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.infrastructure.collected_translation_workdir import (
    CollectedTranslationWorkdir,
)
from mediparse.infrastructure.data_access_guard import check_inputs_access
from mediparse.infrastructure.file_digest import FileArtifact
from mediparse.infrastructure.json_file import JsonModelFile
from mediparse.infrastructure.note_table import ParquetNoteTable
from mediparse.infrastructure.package_versions import InstalledEnvironment
from mediparse.infrastructure.repository_layout import (
    CZECH_COHORT,
    DATA_ROOT,
    RESULTS_ROOT,
)
from mediparse.infrastructure.source_revision import revision_source
from mediparse.infrastructure.translation_workdir import REQUESTS_NAME

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from mediparse.domain.environment import SourceRevision

PACKAGES: Final = ("python", "pyarrow", "pydantic")


def main() -> ExitCode:
    """Načte cesty a nastaví logování.

    Returns:
        Návratový kód ověření korpusu.
    """
    configure_logging()
    return invoke(_command, description=__doc__)


@command
def _command(
    *,
    workdir: Annotated[Path, typer.Option()] = DATA_ROOT / "translation/cohort",
    source: Annotated[Path, typer.Option()] = DATA_ROOT / "cohort.parquet",
    target: Annotated[Path, typer.Option()] = CZECH_COHORT,
    results: ResultsOption = RESULTS_ROOT,
) -> ExitCode:
    """Předá cesty korpusu a konvenčního veřejného výstupu.

    Returns:
        Návratový kód ověření korpusu.
    """
    return run(
        workdir=workdir,
        source=source,
        target=target,
        out=results / "translation/cohort.json",
        environ=os.environ,
        revision=revision_source(os.environ, Path.cwd()),
    )


# Cesty, prostředí a poskytovatel revize jsou nezávislé vstupy composition rootu.
@refusing_invalid_input
def run(  # ruff: ignore[too-many-arguments]
    *,
    workdir: Path,
    source: Path,
    target: Path,
    out: Path,
    environ: Mapping[str, str],
    revision: Callable[[], SourceRevision],
) -> ExitCode:
    """Ověří přístup a korpus, pak zapíše veřejný agregát s provenancí.

    Returns:
        OK po zápisu, REFUSED pro neplatný korpus či zakázaný přístup.
    """
    check_inputs_access(environ, [workdir / REQUESTS_NAME, source, target])
    TranslationCorpusProvenance(
        plan=CollectedTranslationWorkdir(workdir),
        english=ParquetNoteTable(source),
        czech=ParquetNoteTable(target),
        source=FileArtifact(source),
        corpus=FileArtifact(target),
        environment=InstalledEnvironment(PACKAGES, revision),
        manifest=JsonModelFile(out),
    ).run()
    return ExitCode.OK
