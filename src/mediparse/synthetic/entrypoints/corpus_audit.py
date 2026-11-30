"""Vstupní bod lokálního auditu syntetického korpusu proti volnému textu MIMIC-IV-Note.

Konzolový skript ``mediparse-corpus-audit`` spouští jen autor v kontrolovaném
prostředí, mimo veřejné CI i mimo relaci hostovaného modelu. Na výstup jde jen
počet shod a note_id dotčených syntetických zpráv. Pozice shod jdou do reportu
mimo repozitář a shodný text se nevypisuje nikdy.
"""

from __future__ import annotations

import logging
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, assert_never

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
from mediparse.infrastructure.data_access_rules import load_data_access_rules
from mediparse.infrastructure.mimic_tables import TABLES_PATH
from mediparse.synthetic.application.corpus_audit import (
    AuditClean,
    AuditOverlap,
    AuditRefused,
    CorpusAudit,
)
from mediparse.synthetic.domain.corpus_audit import NGRAM_SIZE
from mediparse.synthetic.infrastructure.audit_pin import load_audit_pin
from mediparse.synthetic.infrastructure.audit_workspace import LocalWorkspace
from mediparse.synthetic.infrastructure.mimic_reference import MimicReference
from mediparse.synthetic.infrastructure.overlap_report import OverlapReportFile
from mediparse.synthetic.infrastructure.sampler_config import SAMPLER_CONFIG_PATH
from mediparse.synthetic.infrastructure.synthetic_corpus import (
    CORPUS_ROOT,
    CorpusDirectory,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from mediparse.synthetic.application.corpus_audit import AuditOutcome

logger = logging.getLogger(__name__)


def main() -> ExitCode:
    """Konzolový skript ``mediparse-corpus-audit``.

    Returns:
        Návratový kód auditu.
    """
    configure_logging()
    return run(sys.argv[1:], os.environ)


def run(argv: Sequence[str], environ: Mapping[str, str]) -> ExitCode:
    """Složí audit z adaptérů podle argumentů a přeloží jeho výsledek na návratový kód.

    Returns:
        OK bez shod, BLOCKED při shodě, REFUSED při odmítnutí auditu nebo chybějícím
        či neplatném configu tabulek nebo vzorkovače.
    """
    return invoke(_command, argv, description=__doc__, obj=environ)


@command
def _command(
    ctx: typer.Context,
    *,
    reference: Annotated[
        list[Path],
        typer.Option(
            help="discharge.csv.gz nebo radiology.csv.gz z MIMIC-IV-Note; opakovatelný"
        ),
    ],
    report: Annotated[Path, typer.Option(help="soubor s pozicemi shod mimo repozitář")],
    commit: Annotated[
        str,
        typer.Option(
            parser=argument(commit_sha), help="commit nástroje, git rev-parse HEAD"
        ),
    ],
    root: RootOption = Path(),
) -> ExitCode:
    """Porovná syntetický korpus s připnutými referencemi a zapíše audit.

    Returns:
        OK bez shod, BLOCKED při shodě, REFUSED při neplatném vstupu nebo přístupu.
    """
    corpus = root / CORPUS_ROOT
    tables = root / TABLES_PATH
    config = root / SAMPLER_CONFIG_PATH
    # Context je jediný kanál pro prostředí mimo signaturu příkazu.
    environ = ctx.obj
    references = tuple(reference)
    audit = CorpusAudit(
        workspace=LocalWorkspace(corpus, references, report),
        corpus=CorpusDirectory(corpus),
        references=tuple(MimicReference(path) for path in references),
        report=OverlapReportFile(report),
        access=load_data_access_rules(),
    )
    outcome = audit.run(
        environ,
        commit,
        datetime.now(tz=UTC),  # ruff: ignore[banned-api] — entrypoint pořizuje čas auditu pro manifest
        load_audit_pin(tables, config),
    )
    return _present(outcome, report)


def _present(outcome: AuditOutcome, report: Path) -> ExitCode:
    match outcome:
        case AuditClean(notes=notes, ngrams=ngrams, reference_notes=rows):
            _say(
                f"Audit čistý: {notes} zpráv, {ngrams} n-gramů, {rows} referenčních zpráv."
            )
            return ExitCode.OK
        case AuditOverlap(
            shared_ngrams=shared, colliding_subjects=colliding, notes=notes
        ):
            _say(
                f"Sdílené {NGRAM_SIZE}-gramy: {shared}, kolize subject_id: {colliding}."
            )
            _say(f"Zprávy k přegenerování: {', '.join(notes) or 'žádné'}")
            _say(f"Pozice shod: {report}")
            return ExitCode.BLOCKED
        case AuditRefused(reason=reason):
            logger.error("%s", reason)
            return ExitCode.REFUSED
        case _:
            assert_never(outcome)


def _say(message: str) -> None:
    sys.stdout.write(f"{message}\n")
