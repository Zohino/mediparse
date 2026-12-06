"""Instalace českého modelu MorphoDiTa z příkazové řádky."""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path
from typing import Annotated

import typer

from mediparse.entrypoints.cli import (
    command,
    configure_logging,
    invoke,
    refusing_invalid_input,
)
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.infrastructure.morphodita_model import CZECH_TAGGER, TAGGER_PATH

logger = logging.getLogger(__name__)


@refusing_invalid_input
def run(target: Path, *, archive: Path | None = None) -> ExitCode:
    """Zajistí přítomnost ověřeného modelu.

    Returns:
        OK po instalaci nebo ověření, REFUSED při neplatném archivu.
    """
    model = (
        CZECH_TAGGER
        if archive is None
        else replace(CZECH_TAGGER, url=archive.resolve().as_uri())
    )
    if model.install(target):
        logger.info("Model MorphoDiTa byl stažen: %s", target)
    else:
        logger.info("Model MorphoDiTa už je nainstalovaný: %s", target)
    return ExitCode.OK


def main() -> ExitCode:
    """Nainstaluje model do konvenční cesty relativně k pracovnímu adresáři.

    Returns:
        Návratový kód instalace.
    """
    configure_logging()
    return invoke(_command, description=__doc__)


@command
def _command(
    *,
    archive: Annotated[Path | None, typer.Option(help="Lokální archiv modelu.")] = None,
) -> ExitCode:
    """Předá lokální archiv instalátoru modelu.

    Returns:
        Návratový kód instalace.
    """
    return run(TAGGER_PATH, archive=archive)
