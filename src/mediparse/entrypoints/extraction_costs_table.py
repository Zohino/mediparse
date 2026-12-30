"""Vstupní bod veřejné tabulky nákladů extrakce."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mediparse.application.extraction_costs_table import ExtractionCostsTable
from mediparse.domain.extraction_costs import ExtractionCosts
from mediparse.entrypoints.cli import configure_logging, refusing_invalid_input
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.infrastructure.cost_model_file import load_cost_model
from mediparse.infrastructure.extraction_costs_table import ParquetExtractionCosts
from mediparse.infrastructure.file_digest import LoadedFile
from mediparse.infrastructure.input_file import parse_config_file

if TYPE_CHECKING:
    from pathlib import Path


def main(
    *, costs: tuple[Path, ...], cost_model: Path, output: Path, log: Path
) -> ExitCode:
    """Nastaví log a složí veřejnou tabulku.

    Returns:
        Návratový kód kroku.
    """
    configure_logging(log)
    return run(costs=costs, cost_model=cost_model, output=output)


@refusing_invalid_input
def run(*, costs: tuple[Path, ...], cost_model: Path, output: Path) -> ExitCode:
    """Převede měření JSON na veřejný parquet.

    Returns:
        OK po zápisu, REFUSED pro nesrovnatelná měření.
    """
    ExtractionCostsTable(
        costs=tuple(
            LoadedFile(
                path,
                lambda path: parse_config_file(
                    path, ExtractionCosts.model_validate_json
                ),
            )
            for path in costs
        ),
        cost_model=LoadedFile(cost_model, load_cost_model),
        sink=ParquetExtractionCosts(output),
    ).run()
    return ExitCode.OK
