"""Instalace modelů MorphoDiTa z příkazové řádky."""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from mediparse.domain.language import Language
from mediparse.entrypoints.cli import (
    command,
    configure_logging,
    invoke,
    refusing_invalid_input,
)
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.infrastructure.morphodita_model import MORPHODITA_MODELS

if TYPE_CHECKING:
    from collections.abc import Mapping

logger = logging.getLogger(__name__)


@refusing_invalid_input
def run(root: Path, *, archives: Mapping[Language, Path]) -> ExitCode:
    """Zajistí přítomnost obou ověřených modelů.

    Returns:
        OK po instalaci nebo ověření, REFUSED při neplatném archivu.
    """
    for language, pinned in MORPHODITA_MODELS.items():
        model = (
            replace(pinned, url=archives[language].resolve().as_uri())
            if language in archives
            else pinned
        )
        target = root / model.path
        if model.install(target):
            logger.info("Model MorphoDiTa byl stažen: %s", target)
        else:
            logger.info("Model MorphoDiTa už je nainstalovaný: %s", target)
    return ExitCode.OK


def main() -> ExitCode:
    """Nainstaluje oba modely do konvenčních cest relativně k pracovnímu adresáři.

    Returns:
        Návratový kód instalace.
    """
    configure_logging()
    return invoke(_command, description=__doc__)


@command
def _command(
    *,
    czech_archive: Annotated[
        Path | None, typer.Option(help="Lokální český archiv.")
    ] = None,
    english_archive: Annotated[
        Path | None, typer.Option(help="Lokální anglický archiv.")
    ] = None,
) -> ExitCode:
    """Předá dostupné lokální archivy instalátoru obou modelů.

    Returns:
        Návratový kód instalace.
    """
    return run(
        Path.cwd(),
        archives={
            language: archive
            for language, archive in (
                (Language.CS, czech_archive),
                (Language.EN, english_archive),
            )
            if archive is not None
        },
    )
