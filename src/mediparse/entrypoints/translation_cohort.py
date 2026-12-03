"""Export textů kohorty pro plný překlad; nad MIMIC spouští jen uživatel.

Spuštění z kořene repa: pixi run --frozen mediparse-translation-cohort
Vstup resources/mimic/cohort.parquet, export resources/mimic/translation/cohort/en.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Final

import typer

from mediparse.application.translation_source import TranslationSourceExport
from mediparse.entrypoints.cli import (
    check_private_paths,
    command,
    configure_logging,
    invoke,
    refusing_invalid_input,
)
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.entrypoints.model_corpus_paths import ModelCorpusPaths
from mediparse.infrastructure.data_access_guard import check_inputs_access
from mediparse.infrastructure.note_texts_parquet import ParquetNoteTexts
from mediparse.infrastructure.repository_layout import DATA_ROOT
from mediparse.infrastructure.translation_source import NoteTextDirectory

if TYPE_CHECKING:
    from collections.abc import Mapping


COHORT: Final = ModelCorpusPaths.by_convention(data=DATA_ROOT).cohort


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
    cohort: Annotated[Path, typer.Option()] = COHORT,
    out: Annotated[Path, typer.Option()] = DATA_ROOT / "translation/cohort/en",
) -> ExitCode:
    """Předá cesty exportu kohorty.

    Returns:
        Návratový kód exportu.
    """
    check_private_paths(out)
    return run(cohort=cohort, out=out, environ=os.environ)


@refusing_invalid_input
def run(*, cohort: Path, out: Path, environ: Mapping[str, str]) -> ExitCode:
    """Vyexportuje všechny texty kohorty po ověření přístupu.

    Returns:
        OK po exportu, REFUSED při neplatném vstupu nebo přístupu.

    Raises:
        InvalidInputError: Existující export; dekorátor převede na REFUSED.
    """
    check_inputs_access(environ, (cohort,))
    TranslationSourceExport(ParquetNoteTexts(cohort), NoteTextDirectory(out)).run()
    return ExitCode.OK
