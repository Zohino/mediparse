"""Vstupní bod zadání verbalizace: vypíše přesný text, který dostane model pro jednu zprávu.

Konzolový skript ``mediparse-verbalization-prompt`` pracuje jen s plány, configem
a šablonou v repu; data MIMIC nečte.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Annotated

import typer

from mediparse.entrypoints.cli import (
    command,
    configure_logging,
    invoke,
)
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.synthetic.application.verbalization_prompt import VerbalizationPrompt
from mediparse.synthetic.entrypoints.corpus_cli import (
    PlansOption,
    SamplerConfigOption,
    TemplateOption,
)
from mediparse.synthetic.infrastructure.plans_file import PLANS_PATH, PlansFile
from mediparse.synthetic.infrastructure.sampler_config import (
    SAMPLER_CONFIG_PATH,
    load_sampler_config,
)
from mediparse.synthetic.infrastructure.verbalization_template import (
    VERBALIZATION_TEMPLATE_PATH,
    load_verbalization_template,
)

if TYPE_CHECKING:
    from collections.abc import Sequence


def main() -> ExitCode:
    """Konzolový skript ``mediparse-verbalization-prompt``.

    Returns:
        Návratový kód.
    """
    configure_logging()
    return run(sys.argv[1:])


def run(argv: Sequence[str]) -> ExitCode:
    """Složí zadání pro note_id z plánů, configu a šablony a vypíše ho.

    Returns:
        OK po vypsání zadání, REFUSED pro neznámé note_id nebo chybějící či neplatný
        vstupní soubor.
    """
    return invoke(_command, argv, description=__doc__)


@command
def _command(
    note_id: Annotated[
        str, typer.Argument(help="note_id zprávy, například 90000001-DS-1")
    ],
    *,
    plans: PlansOption = PLANS_PATH,
    config: SamplerConfigOption = SAMPLER_CONFIG_PATH,
    template: TemplateOption = VERBALIZATION_TEMPLATE_PATH,
) -> ExitCode:
    """Vypíše zadání verbalizace pro jednu syntetickou zprávu.

    Returns:
        OK po vypsání zadání, REFUSED při neznámé zprávě nebo neplatném vstupu.
    """
    prompt = VerbalizationPrompt(PlansFile(plans)).run(
        note_id,
        load_verbalization_template(template),
        load_sampler_config(config),
    )
    sys.stdout.write(prompt)
    return ExitCode.OK
