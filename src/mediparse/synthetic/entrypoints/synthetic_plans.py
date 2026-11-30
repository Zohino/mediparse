"""Vstupní bod vzorkovače plánů syntetického korpusu.

Konzolový skript ``mediparse-sample-plans`` vylosuje z configu plány zpráv a zapíše
je do ``resources/synthetic/plans.jsonl``. Není to krok pipeline: korpus se generuje
jednou a commituje se.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from random import Random
from typing import TYPE_CHECKING, Annotated

import typer

from mediparse.entrypoints.cli import (
    command,
    configure_logging,
    invoke,
)
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.synthetic.application.plan_sampling import PlanSampling
from mediparse.synthetic.entrypoints.corpus_cli import (
    PlansOption,
    SamplerConfigOption,
)
from mediparse.synthetic.infrastructure.plans_file import (
    LABELS_PATH,
    PLANS_PATH,
    SyntheticPlanFiles,
)
from mediparse.synthetic.infrastructure.sampler_config import (
    SAMPLER_CONFIG_PATH,
    load_sampler_config,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

logger = logging.getLogger(__name__)


def main() -> ExitCode:
    """Konzolový skript ``mediparse-sample-plans``.

    Returns:
        Návratový kód vzorkovače.
    """
    configure_logging()
    return run(sys.argv[1:])


def run(argv: Sequence[str]) -> ExitCode:
    """Složí vzorkovač z configu a souboru plánů a spustí ho.

    Returns:
        OK po zapsání plánů, REFUSED pro chybějící nebo neplatný config.
    """
    return invoke(_command, argv, description=__doc__)


@command
def _command(
    *,
    config: SamplerConfigOption = SAMPLER_CONFIG_PATH,
    output: PlansOption = PLANS_PATH,
    labels: Annotated[Path, typer.Option(help="soubor labelů CSV")] = LABELS_PATH,
) -> ExitCode:
    """Vylosuje plány ze vzorkovače a zapíše je spolu s labely.

    Returns:
        OK po zápisu plánů, REFUSED při neplatném configu.
    """
    store = SyntheticPlanFiles(output, labels)
    sampling = PlanSampling(store=store, random_source=Random)
    count = sampling.run(load_sampler_config(config))
    logger.info("Zapsáno %d plánů do %s a labelů do %s.", count, output, labels)
    return ExitCode.OK
