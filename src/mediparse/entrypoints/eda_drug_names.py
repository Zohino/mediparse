"""Nástroj pro přípravu převodu názvů předpisů před renderem EDA."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from mediparse.application.drug_names import DrugNameMapping
from mediparse.entrypoints.cli import (
    RootOption,
    check_private_paths,
    command,
    configure_logging,
    invoke,
)
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.infrastructure.diagnosis_candidates_file import CANDIDATES_PATH
from mediparse.infrastructure.drug_names_table import (
    DRUG_NAMES_FILE,
    ParquetDrugNames,
    PrescriptionDrugNames,
)
from mediparse.infrastructure.eda_duckdb import EdaDatabase
from mediparse.infrastructure.reference_rules_file import load_reference_rules

if TYPE_CHECKING:
    from collections.abc import Mapping


def run(parquet: Path, root: Path, out: Path, environ: Mapping[str, str]) -> None:
    """Složí převod po ověření přístupu k požadované tabulce."""
    database = EdaDatabase(parquet, environ)
    database.required_views(["prescriptions"])
    DrugNameMapping(
        load_reference_rules(
            root / "config/extraction_terms.json",
            candidates=root / CANDIDATES_PATH,
            icd=root / "resources/icd",
        ),
        PrescriptionDrugNames(database),
        ParquetDrugNames(out / DRUG_NAMES_FILE),
    ).run()


def main() -> ExitCode:
    """Nastaví logování a spustí příkaz.

    Returns:
        OK při dokončení, REFUSED při odmítnutí vstupu.
    """
    configure_logging()
    return invoke(_command, description=__doc__)


@command
def _command(
    *,
    parquet: Annotated[Path, typer.Option()],
    out: Annotated[Path, typer.Option()],
    root: RootOption = Path(),
) -> ExitCode:
    """Ověří soukromý výstup a spustí převod.

    Returns:
        OK při dokončení.
    """
    check_private_paths(out)
    run(parquet, root, out, os.environ)
    return ExitCode.OK
