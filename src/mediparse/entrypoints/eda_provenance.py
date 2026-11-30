"""Provenance renderu dokumentu EDA pro přílohy na knitru."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Final

import typer

from mediparse.entrypoints.cli import (
    RootOption,
    configure_logging,
    invoke,
    refusing_invalid_input,
)
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.infrastructure.file_digest import file_sha256
from mediparse.infrastructure.json_file import StringMapping, write_model
from mediparse.infrastructure.package_versions import installed_versions
from mediparse.infrastructure.source_revision import GitRevision
from mediparse.infrastructure.synthetic_marker import read_marker
from mediparse.infrastructure.table_provenance import verified_table_provenance

LOCK_NAME: Final = "pixi.lock"
PACKAGES: Final = ("python", "duckdb")


def provenance(root: Path, parquet: Path) -> dict[str, str]:
    """Složí provenance renderu: revizi zdroje, otisk zámku, zdroj dat a verze.

    Args:
        root: Kořen repozitáře s ``pixi.lock``.
        parquet: Adresář tabulek parquet, ze kterých dokument čte.

    Returns:
        Popisek a hodnota ve stabilním pořadí pro tabulku přílohy.
    """
    revision = GitRevision(root).read()
    return {
        "commit": revision.commit,
        "dirty": str(revision.dirty).lower(),
        "pixi_lock_sha256": file_sha256(root / LOCK_NAME),
        **_data_source(parquet),
        **installed_versions(PACKAGES),
    }


def _data_source(parquet: Path) -> dict[str, str]:
    marker = read_marker(parquet)
    if marker is not None:
        source = "syntetické tabulky"
        if marker.prefix is not None:
            source += f" (prefix {marker.prefix})"
        return {"data_source": source}
    details = {"data_source": "tabulky parquet ověřené proti vazbě na otisky CSV"}
    for path in sorted(parquet.glob("*.parquet")):
        source = verified_table_provenance(path)
        details[f"csv_sha256 {path.stem}"] = source.source_sha256
        details[f"parquet_sha256 {path.stem}"] = source.sha256
    return details


def run(root: Path, parquet: Path, out: Path) -> None:
    """Zapíše provenance renderu do souboru pro nezávislé čtení v R."""
    write_model(out, StringMapping(provenance(root, parquet)))


def main() -> ExitCode:
    """Nastaví logování a načte cesty zdrojů a výstupu.

    Returns:
        OK po zápisu, REFUSED při odmítnutém vstupu.
    """
    configure_logging()
    return invoke(_command, description=__doc__)


@refusing_invalid_input
def _command(
    *,
    parquet: Annotated[Path, typer.Option()],
    out: Annotated[Path, typer.Option()],
    root: RootOption,
) -> ExitCode:
    """Odvodí vstupy repozitáře a spustí přípravu EDA.

    Returns:
        OK při dokončení, REFUSED při neplatném vstupu.
    """
    run(root, parquet, out)
    return ExitCode.OK
