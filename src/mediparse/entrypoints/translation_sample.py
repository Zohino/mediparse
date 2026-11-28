"""Export vzorku překladu; nad MIMIC spouští jen uživatel.

pixi run --frozen mediparse-translation-sample --parquet resources/mimic/parquet
--out resources/mimic/translation/pilot/en
"""

from __future__ import annotations

import argparse
import itertools
import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING

from mediparse.domain.inputs import InvalidInputError
from mediparse.entrypoints.cli import configure_logging, refusing_invalid_input
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.infrastructure.eda_duckdb import EdaDatabase
from mediparse.infrastructure.note_tokens_sample import SampleNoteTexts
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    return run(parquet=args.parquet, out=args.out, environ=os.environ)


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
