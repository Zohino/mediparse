"""Instalace českého modelu MorphoDiTa z příkazové řádky."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from mediparse.entrypoints.cli import configure_logging, refusing_invalid_input
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.infrastructure.morphodita_model import CZECH_TAGGER, TAGGER_PATH

if TYPE_CHECKING:
    from pathlib import Path

logger = logging.getLogger(__name__)


@refusing_invalid_input
def run(target: Path) -> ExitCode:
    """Zajistí přítomnost ověřeného modelu.

    Returns:
        OK po instalaci nebo ověření, REFUSED při neplatném archivu.
    """
    if CZECH_TAGGER.install(target):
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
    return run(TAGGER_PATH)
