"""Export vzorku překladu; nad MIMIC spouští jen uživatel.

Spuštění z kořene repa: pixi run --frozen mediparse-translation-sample
Vstup resources/mimic/parquet, export resources/mimic/translation/pilot/en.
"""

from __future__ import annotations

import itertools
import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from mediparse.domain.inputs import InvalidInputError
from mediparse.entrypoints.cli import (
    check_private_paths,
    command,
    configure_logging,
    invoke,
    refusing_invalid_input,
)
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.infrastructure.eda_duckdb import EdaDatabase
from mediparse.infrastructure.note_tokens_sample import SampleNoteTexts
from mediparse.infrastructure.repository_layout import DATA_ROOT
from mediparse.infrastructure.translation_pilot_workdir import write_note_texts

if TYPE_CHECKING:
    from collections.abc import Mapping

logger = logging.getLogger(__name__)


def main() -> ExitCode:
    """Načte cesty exportu a nastaví logování.

    Returns:
        Návratový kód exportu.
    """
    configure_logging()
    return invoke(_command, description=__doc__)


@command
def _command(
    *,
    parquet: Annotated[Path, typer.Option()] = DATA_ROOT / "parquet",
    out: Annotated[Path, typer.Option()] = DATA_ROOT / "translation/pilot/en",
) -> ExitCode:
    """Předá cesty exportu vzorku.

    Returns:
        Návratový kód exportu.
    """
    check_private_paths(out)
    return run(parquet=parquet, out=out, environ=os.environ)


@refusing_invalid_input
def run(*, parquet: Path, out: Path, environ: Mapping[str, str]) -> ExitCode:
    """Vyexportuje neprázdné zprávy stejného vzorku jako sešit 4.

    Returns:
        OK po exportu, REFUSED při neplatném vstupu nebo přístupu.

    Raises:
        InvalidInputError: Existující export; dekorátor převede na REFUSED.
    """
    if any(out.glob("*.txt")):
        msg = "Výstupní adresář už obsahuje textové soubory."
        raise InvalidInputError(msg)
    count = write_note_texts(
        out,
        itertools.chain.from_iterable(
            SampleNoteTexts(EdaDatabase(parquet, environ), "discharge").batches()
        ),
    )
    logger.info("Zapsáno %d zpráv.", count)
    return ExitCode.OK
