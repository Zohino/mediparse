"""Složení české kohorty smoketestu z výběru a veřejné české syntetiky."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mediparse.domain.language import Language
from mediparse.entrypoints.cli import configure_logging, refusing_invalid_input
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.infrastructure.data_access_guard import check_inputs_access
from mediparse.infrastructure.note_table import ParquetNoteTable
from mediparse.synthetic.application.czech_cohort import CzechCohort

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path


@dataclass(frozen=True, kw_only=True)
class CzechCohortPaths:
    """Cesty vybrané kohorty, české syntetiky a české varianty kohorty."""

    cohort: Path
    czech: Path
    output: Path


def main(*, paths: CzechCohortPaths, log: Path) -> ExitCode:
    """Nastaví log kroku a spustí tvorbu české kohorty.

    Returns:
        Návratový kód kroku.
    """
    configure_logging(log)
    return run(paths=paths, environ=os.environ)


@refusing_invalid_input
def run(*, paths: CzechCohortPaths, environ: Mapping[str, str]) -> ExitCode:
    """Ověří přístup ke kohortě a přiřadí jí texty české syntetiky.

    Returns:
        OK po zápisu; REFUSED pro nepovolený vstup nebo chybějící český protějšek.
    """
    check_inputs_access(environ, (paths.cohort,))
    CzechCohort(
        source=ParquetNoteTable(paths.cohort),
        texts=ParquetNoteTable(paths.czech).texts(Language.CS),
        sink=ParquetNoteTable(paths.output),
    ).run()
    return ExitCode.OK
