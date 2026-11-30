"""Vstupní bod převzetí parametrů pětice z exportu sešitu 8 do configu vzorkovače.

Konzolový skript ``mediparse-synthetic-parameters`` nahradí v configu prevalence,
matici společného výskytu, zmínky diagnóz a počet zpráv. Není to krok pipeline:
spouští ho autor korpusu po renderu sešitu 8.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from mediparse.entrypoints.cli import (
    command,
    configure_logging,
    invoke,
)
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.synthetic.application.synthetic_parameters import ParameterTransfer
from mediparse.synthetic.entrypoints.corpus_cli import (
    SamplerConfigOption,
)
from mediparse.synthetic.infrastructure.sampler_config import (
    SAMPLER_CONFIG_PATH,
    SamplerConfigFile,
)
from mediparse.synthetic.infrastructure.synthetic_parameters_file import (
    PARAMETERS_PATH,
    SyntheticParametersFile,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

logger = logging.getLogger(__name__)


def main() -> ExitCode:
    """Konzolový skript ``mediparse-synthetic-parameters``.

    Returns:
        Návratový kód převzetí.
    """
    configure_logging()
    return run(sys.argv[1:])


def run(argv: Sequence[str]) -> ExitCode:
    """Složí převzetí z exportu a configu a spustí ho.

    Returns:
        OK po zápisu configu, REFUSED s důvodem v logu, když export nebo výsledný config nejsou platné;
        config se pak nezměnil.
    """
    return invoke(_command, argv, description=__doc__)


@command
def _command(
    *,
    export: Annotated[
        Path, typer.Option(help="export sešitu 8 (JSON)")
    ] = PARAMETERS_PATH,
    config: SamplerConfigOption = SAMPLER_CONFIG_PATH,
) -> ExitCode:
    """Přenese parametry pětice z exportu sešitu 8 do configu vzorkovače.

    Returns:
        OK po přenosu, REFUSED při neplatném exportu nebo výsledném configu.
    """
    transfer = ParameterTransfer(
        export=SyntheticParametersFile(export),
        config=SamplerConfigFile(config),
    )
    notes = transfer.run()
    logger.info("Config %s přepsán, patients.notes = %d.", config, notes)
    return ExitCode.OK
