"""Vstupní bod tabulek EDA z korpusu syntetických zpráv s kanárkem."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from mediparse.entrypoints.cli import (
    RootOption,
    command,
    configure_logging,
    invoke,
)
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.infrastructure.diagnosis_candidates_file import (
    CANDIDATES_PATH,
    load_diagnosis_codes,
)
from mediparse.infrastructure.input_corpus_rule import (
    CORPUS_RULE_PATH,
    load_input_corpus_rule,
)
from mediparse.infrastructure.mimic_inventory import MIMIC_MANIFEST_PATH, read_manifest
from mediparse.infrastructure.section_lexicon_config import (
    SECTION_LEXICON_PATH,
    load_section_lexicon,
)
from mediparse.infrastructure.synthetic_marker import MarkerFile
from mediparse.synthetic.application.eda_synthetic_tables import EdaSyntheticExport
from mediparse.synthetic.infrastructure.plans_file import PLANS_PATH, PlansFile
from mediparse.synthetic.infrastructure.synthetic_tables import (
    SYNTHETIC_MIMIC_TABLES,
    TableDirectory,
)

if TYPE_CHECKING:
    from collections.abc import Sequence


def main() -> ExitCode:
    """Konzolový skript ``mediparse-eda-synthetic-tables``.

    Returns:
        Návratový kód.
    """
    configure_logging()
    return run(sys.argv[1:])


def run(argv: Sequence[str]) -> ExitCode:
    """Zapíše tabulky manifestu a značku s počtem propouštěcích zpráv.

    Returns:
        OK po zápisu; REFUSED pro chybějící či neplatný vstup, nespárovaný korpus
        nebo zdroj bez značky syntetiky.
    """
    return invoke(_command, argv, description=__doc__)


@command
def _command(
    *,
    out: Annotated[Path, typer.Option()],
    prefix: Annotated[str, typer.Option()],
    root: RootOption = Path(),
) -> ExitCode:
    """Zapíše tabulky ze zdrojů pod kořenem repozitáře.

    Returns:
        OK po zápisu všech tabulek.
    """
    shapes = read_manifest(root / MIMIC_MANIFEST_PATH)
    codes = load_diagnosis_codes(root / CANDIDATES_PATH)
    lexicon = load_section_lexicon(root / SECTION_LEXICON_PATH)
    text_chars = load_input_corpus_rule(root / CORPUS_RULE_PATH).min_chars
    EdaSyntheticExport(
        PlansFile(root / PLANS_PATH),
        TableDirectory(root / SYNTHETIC_MIMIC_TABLES),
        TableDirectory(out),
        MarkerFile(root / SYNTHETIC_MIMIC_TABLES),
    ).run(codes, lexicon, shapes, prefix=prefix, text_chars=text_chars)
    return ExitCode.OK
