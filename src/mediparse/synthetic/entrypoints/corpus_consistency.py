"""Vstupní bod kontrol souladu syntetického korpusu s plány.

Konzolový skript ``mediparse-corpus-check`` vypíše porušení pravidel jedné zprávy
a note_id zpráv k přegenerování; nesoulad počtu značek ___ v překladu hlásí jako
upozornění, které neblokuje. Pracuje jen se syntetickým korpusem, proto smí
běžet kdekoli, i v CI.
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
from mediparse.synthetic.application.corpus_consistency import CorpusConsistency
from mediparse.synthetic.entrypoints.corpus_cli import (
    CorpusOption,
    PlansOption,
    SamplerConfigOption,
)
from mediparse.synthetic.infrastructure.plans_file import PLANS_PATH, PlansFile
from mediparse.synthetic.infrastructure.sampler_config import (
    SAMPLER_CONFIG_PATH,
    load_sampler_config,
)
from mediparse.synthetic.infrastructure.synthetic_corpus import (
    CORPUS_ROOT,
    CorpusDirectory,
)

if TYPE_CHECKING:
    from collections.abc import Sequence


def main() -> ExitCode:
    """Konzolový skript ``mediparse-corpus-check``.

    Returns:
        Návratový kód kontrol.
    """
    configure_logging()
    return run(sys.argv[1:])


def run(argv: Sequence[str]) -> ExitCode:
    """Složí kontroly z plánů, korpusu a configu a vypíše zprávy k přegenerování.

    Returns:
        OK, když zprávy odpovídají plánům, neprázdný korpus modelu a překlad originálu
        (upozornění neblokují), jinak BLOCKED;
        REFUSED pro chybějící nebo neplatný vstupní soubor.
    """
    return invoke(_command, argv, description=__doc__)


@command
def _command(
    *,
    corpus: CorpusOption = CORPUS_ROOT,
    plans: PlansOption = PLANS_PATH,
    config: SamplerConfigOption = SAMPLER_CONFIG_PATH,
) -> ExitCode:
    """Zkontroluje soulad korpusu s plány a vypíše zprávy k přegenerování.

    Returns:
        OK při souladu, BLOCKED při porušení pravidel, REFUSED při neplatném vstupu.
    """
    check = CorpusConsistency(plans=PlansFile(plans), corpus=CorpusDirectory(corpus))
    report = check.run(load_sampler_config(config))
    for result in report.notes:
        sys.stdout.writelines(
            f"{result.note_id}: {reason}\n" for reason in result.reasons
        )
    sys.stdout.writelines(f"Korpus: {reason}\n" for reason in report.corpus)
    sys.stdout.writelines(f"Upozornění: {notice}\n" for notice in report.notices)
    if not report.notes and not report.corpus:
        sys.stdout.write("Kontroly souladu: korpus odpovídá plánům i modelu.\n")
        return ExitCode.OK
    if report.notes:
        notes = ", ".join(result.note_id for result in report.notes)
        sys.stdout.write(f"Zprávy k přegenerování: {notes}\n")
    return ExitCode.BLOCKED
