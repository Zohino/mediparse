"""Vstupní bod provenance překladu: k provenance auditovaného korpusu doplní, čím a odkud vznikl český korpus.

Konzolový skript ``mediparse-translation-provenance`` čte pracovní adresář překladu
(požadavky, běhy a výstupy), ověří, že český korpus je jeho výsledkem pro současné
anglické originály, a zapíše část ``translation``. Provenance generování ponechá.
S daty MIMIC nepracuje, jen s jejich oficiálními otisky z configu.
"""

from __future__ import annotations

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
from mediparse.infrastructure.mimic_tables import TABLES_PATH
from mediparse.synthetic.application.translation_provenance import TranslationProvenance
from mediparse.synthetic.entrypoints.corpus_cli import (
    CorpusOption,
    SamplerConfigOption,
    TablesOption,
)
from mediparse.synthetic.entrypoints.provenance_exit import provenance_exit_code
from mediparse.synthetic.infrastructure.audit_pin import load_audit_pin
from mediparse.synthetic.infrastructure.sampler_config import SAMPLER_CONFIG_PATH
from mediparse.synthetic.infrastructure.synthetic_corpus import (
    CORPUS_ROOT,
    PROVENANCE_NAME,
    CorpusDirectory,
)
from mediparse.synthetic.infrastructure.translation_workdir import (
    WORKDIR_PATH,
    TranslationWorkdir,
)

if TYPE_CHECKING:
    from collections.abc import Sequence


def main() -> ExitCode:
    """Konzolový skript ``mediparse-translation-provenance``.

    Returns:
        Návratový kód.
    """
    configure_logging()
    return run(sys.argv[1:])


def run(argv: Sequence[str]) -> ExitCode:
    """Složí provenance překladu z pracovního adresáře a zapíše ji ke korpusu.

    Returns:
        OK po zapsání, REFUSED při neplatném vstupním souboru, pracovním adresáři
        nebo korpusu, který neodpovídá auditu či překladu.
    """
    return invoke(_command, argv, description=__doc__)


@command
def _command(
    *,
    workdir: Annotated[
        Path,
        typer.Option(
            help="pracovní adresář překladu s requests.jsonl a výstupy a běhy (i po shardech)"
        ),
    ] = WORKDIR_PATH,
    corpus: CorpusOption = CORPUS_ROOT,
    tables: TablesOption = TABLES_PATH,
    config: SamplerConfigOption = SAMPLER_CONFIG_PATH,
) -> ExitCode:
    """Doplní provenanci českého překladu podle ověřeného pracovního adresáře.

    Returns:
        OK po zápisu, REFUSED při rozporu překladu s korpusem nebo auditem.
    """
    outcome = TranslationProvenance(
        CorpusDirectory(corpus), TranslationWorkdir(workdir)
    ).run(
        load_audit_pin(tables, config),
    )
    return provenance_exit_code(
        outcome, f"Provenance překladu zapsána do {corpus / PROVENANCE_NAME}."
    )
