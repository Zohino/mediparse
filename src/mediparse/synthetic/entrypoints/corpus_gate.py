"""Vstupní bod brány syntetického korpusu: do repozitáře smí jen korpus, jehož otisk sedí se záznamem auditu proti připnuté referenci a jehož provenance na tento audit ukazuje.

Konzolový skript ``mediparse-corpus-gate`` běží jako hook prek při commitu i pushi
a jako test v CI. S daty MIMIC nepracuje, jen s jejich oficiálními otisky z configu,
proto smí běžet i ve veřejném CI.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from mediparse.entrypoints.cli import (
    command,
    configure_logging,
    invoke,
)
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.infrastructure.mimic_tables import TABLES_PATH
from mediparse.synthetic.application.corpus_gate import CorpusGate
from mediparse.synthetic.entrypoints.corpus_cli import (
    CorpusOption,
    SamplerConfigOption,
    TablesOption,
)
from mediparse.synthetic.infrastructure.audit_pin import load_audit_pin
from mediparse.synthetic.infrastructure.sampler_config import SAMPLER_CONFIG_PATH
from mediparse.synthetic.infrastructure.synthetic_corpus import (
    CORPUS_ROOT,
    CorpusDirectory,
)

if TYPE_CHECKING:
    from collections.abc import Sequence


def main() -> ExitCode:
    """Konzolový skript ``mediparse-corpus-gate``.

    Returns:
        Návratový kód brány.
    """
    configure_logging()
    return run(sys.argv[1:])


def run(argv: Sequence[str]) -> ExitCode:
    """Složí bránu nad korpusem z argumentů a přeloží porušení na návratový kód.

    Returns:
        OK, když korpus neexistuje nebo odpovídá auditu i provenance, jinak BLOCKED;
        REFUSED pro chybějící nebo neplatný config tabulek či vzorkovače.
    """
    return invoke(_command, argv, description=__doc__)


@command
def _command(
    *,
    corpus: CorpusOption = CORPUS_ROOT,
    tables: TablesOption = TABLES_PATH,
    config: SamplerConfigOption = SAMPLER_CONFIG_PATH,
) -> ExitCode:
    """Ověří, že korpus odpovídá auditu a provenanci.

    Returns:
        OK pro přípustný korpus, BLOCKED při porušení podmínek, REFUSED při neplatném vstupu.
    """
    gate = CorpusGate(CorpusDirectory(corpus))
    violations = gate.run(
        load_audit_pin(tables, config),
    )
    sys.stdout.writelines(f"{violation}\n" for violation in violations)
    return ExitCode.BLOCKED if violations else ExitCode.OK
