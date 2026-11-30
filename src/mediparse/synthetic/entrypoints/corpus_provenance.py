"""Vstupní bod provenance syntetického korpusu: po čistém auditu zapíše, čím a podle čeho korpus vznikl.

Konzolový skript ``mediparse-corpus-provenance`` dostane model, verzi Claude Code,
den generování a commit specifikace jako argumenty; git ani Claude Code nevolá.
Seed, otisk configu vzorkovače a otisk zadání všech zpráv bere ze souborů v repu.
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from mediparse.domain.digest import commit_sha
from mediparse.entrypoints.cli import (
    RootOption,
    argument,
    command,
    configure_logging,
    invoke,
)
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.infrastructure.file_digest import file_sha256
from mediparse.infrastructure.mimic_tables import TABLES_PATH
from mediparse.synthetic.application.corpus_provenance import (
    CorpusProvenance,
)
from mediparse.synthetic.domain.corpus_provenance import (
    Generation,
    model_id,
    prompts_sha256,
    semantic_version,
)
from mediparse.synthetic.entrypoints.provenance_exit import provenance_exit_code
from mediparse.synthetic.infrastructure.audit_pin import load_audit_pin
from mediparse.synthetic.infrastructure.plans_file import PLANS_PATH, PlansFile
from mediparse.synthetic.infrastructure.sampler_config import (
    SAMPLER_CONFIG_PATH,
    load_sampler_config,
)
from mediparse.synthetic.infrastructure.synthetic_corpus import (
    CORPUS_ROOT,
    PROVENANCE_NAME,
    CorpusDirectory,
)
from mediparse.synthetic.infrastructure.verbalization_template import (
    VERBALIZATION_TEMPLATE_PATH,
    load_verbalization_template,
)

if TYPE_CHECKING:
    from collections.abc import Sequence


def main() -> ExitCode:
    """Konzolový skript ``mediparse-corpus-provenance``.

    Returns:
        Návratový kód.
    """
    configure_logging()
    return run(sys.argv[1:])


def run(argv: Sequence[str]) -> ExitCode:
    """Složí provenance z argumentů a souborů v repu a zapíše ji ke korpusu.

    Returns:
        OK po zapsání provenance, REFUSED při neplatném vstupním souboru nebo korpusu bez čistého auditu.
    """
    return invoke(_command, argv, description=__doc__)


@command
def _command(
    *,
    model: Annotated[
        str,
        typer.Option(
            parser=argument(model_id),
            help="model, který zprávy napsal, např. claude-sonnet-5-5",
        ),
    ],
    claude_code_version: Annotated[
        str,
        typer.Option(
            parser=argument(semantic_version), help="verze Claude Code při generování"
        ),
    ],
    date: Annotated[
        date,
        typer.Option(
            parser=argument(date.fromisoformat),
            help="den dokončení generování ve tvaru RRRR-MM-DD",
        ),
    ],
    specification_commit: Annotated[
        str,
        typer.Option(
            parser=argument(commit_sha),
            help="commit docs/synthetic-corpus.md, podle kterého korpus vznikl",
        ),
    ],
    root: RootOption = Path(),
) -> ExitCode:
    """Zapíše údaje o generování a vazbu na čistý audit korpusu.

    Returns:
        OK po zápisu, REFUSED při neplatných vstupech nebo korpusu bez čistého auditu.
    """
    corpus = root / CORPUS_ROOT
    tables = root / TABLES_PATH
    config = root / SAMPLER_CONFIG_PATH
    plans = root / PLANS_PATH
    template = root / VERBALIZATION_TEMPLATE_PATH
    parsed = load_sampler_config(config)
    prompts = prompts_sha256(
        load_verbalization_template(template),
        PlansFile(plans).load(),
        parsed,
    )
    generation = Generation(
        seed=parsed.seed,
        sampler_config_sha256=file_sha256(config),
        prompts_sha256=prompts,
        model=model,
        claude_code_version=claude_code_version,
        generated_on=date,
        specification_commit=specification_commit,
    )
    outcome = CorpusProvenance(CorpusDirectory(corpus)).run(
        generation,
        load_audit_pin(tables, config),
    )
    return provenance_exit_code(
        outcome, f"Provenance zapsána do {corpus / PROVENANCE_NAME}."
    )
