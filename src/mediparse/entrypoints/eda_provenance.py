"""Provenance renderu dokumentu EDA pro přílohy na knitru."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Final

import typer

from mediparse.application.render_provenance import RenderProvenance
from mediparse.entrypoints.cli import (
    RootOption,
    command,
    configure_logging,
    invoke,
)
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.infrastructure.file_digest import FileArtifact
from mediparse.infrastructure.json_file import StringMappingFile
from mediparse.infrastructure.package_versions import InstalledEnvironment
from mediparse.infrastructure.source_revision import GitRevision
from mediparse.infrastructure.synthetic_marker import MarkerFile
from mediparse.infrastructure.table_provenance import VerifiedTables

LOCK_NAME: Final = "pixi.lock"
PACKAGES: Final = ("python", "duckdb")


def run(root: Path, parquet: Path, out: Path) -> None:
    """Zapíše provenance renderu do souboru pro nezávislé čtení v R."""
    RenderProvenance(
        InstalledEnvironment(PACKAGES, GitRevision(root).read),
        FileArtifact(root / LOCK_NAME),
        MarkerFile(parquet),
        VerifiedTables({path.stem: path for path in sorted(parquet.glob("*.parquet"))}),
        StringMappingFile(out),
    ).run()


def main() -> ExitCode:
    """Nastaví logování a načte cesty zdrojů a výstupu.

    Returns:
        OK po zápisu, REFUSED při odmítnutém vstupu.
    """
    configure_logging()
    return invoke(_command, description=__doc__)


@command
def _command(
    *,
    parquet: Annotated[Path, typer.Option()],
    out: Annotated[Path, typer.Option()],
    root: RootOption,
) -> ExitCode:
    """Zapíše provenanci renderu pro zadaný repozitář a tabulky.

    Returns:
        OK při dokončení, REFUSED při neplatném vstupu.
    """
    run(root, parquet, out)
    return ExitCode.OK
