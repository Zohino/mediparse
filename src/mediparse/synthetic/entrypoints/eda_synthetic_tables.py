"""Vstupní bod tabulek EDA z korpusu syntetických zpráv s kanárkem."""

from __future__ import annotations

import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from mediparse.domain.language import Language
from mediparse.entrypoints.cli import (
    RootOption,
    configure_logging,
    invoke,
    refusing_invalid_input,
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
from mediparse.infrastructure.parquet_file import write_string_table
from mediparse.infrastructure.section_lexicon_config import (
    SECTION_LEXICON_PATH,
    load_section_lexicon,
)
from mediparse.infrastructure.synthetic_marker import SyntheticMarker, write_marker
from mediparse.synthetic.domain.corpus_tables import corpus_tables
from mediparse.synthetic.domain.synthetic_bhc import bhc_rows
from mediparse.synthetic.domain.synthetic_mimic import input_notes
from mediparse.synthetic.domain.synthetic_sentinel import (
    section_tokens,
    sentinel_tables,
)
from mediparse.synthetic.infrastructure.plans_file import PLANS_PATH, PlansFile
from mediparse.synthetic.infrastructure.synthetic_corpus import (
    CORPUS_ROOT,
    CorpusDirectory,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mediparse.domain.icd import DiagnosisCodes
    from mediparse.domain.input_note import InputNote
    from mediparse.domain.mimic_table import TableShape
    from mediparse.domain.section_headers import SectionLexicon
    from mediparse.synthetic.domain.note_plan import NotePlan

logger = logging.getLogger(__name__)


def main() -> ExitCode:
    """Konzolový skript ``mediparse-eda-synthetic-tables``.

    Returns:
        Návratový kód.
    """
    configure_logging()
    return run(sys.argv[1:])


@refusing_invalid_input
def run(argv: Sequence[str]) -> ExitCode:
    """Zapíše tabulky manifestu a značku s počtem propouštěcích zpráv.

    Returns:
        OK po zápisu; REFUSED pro chybějící či neplatný vstup nebo nespárovaný korpus.
    """
    return invoke(_command, argv, description=__doc__)


@refusing_invalid_input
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
    plans = PlansFile(root / PLANS_PATH).load()
    notes = input_notes(
        plans, CorpusDirectory(root / CORPUS_ROOT).notes(Language.EN), Language.EN
    )
    lexicon = load_section_lexicon(root / SECTION_LEXICON_PATH)
    tables = eda_tables(
        plans,
        notes,
        load_diagnosis_codes(root / CANDIDATES_PATH),
        lexicon,
        shapes,
        prefix=prefix,
        text_chars=load_input_corpus_rule(root / CORPUS_RULE_PATH).min_chars,
    )
    for table, rows in tables.items():
        write_string_table(out / f"{table}.parquet", shapes[table].columns, rows)
    write_marker(out, SyntheticMarker(prefix=prefix, rows=len(notes)))
    logger.info("%d syntetických tabulek v %s", len(shapes), out)
    return ExitCode.OK


# Vstupy kompozice zůstávají explicitní, bez konfiguračního typu jen pro předávání polí.
def eda_tables(  # ruff: ignore[too-many-arguments]
    plans: Sequence[NotePlan],
    notes: Sequence[InputNote],
    codes: DiagnosisCodes,
    lexicon: SectionLexicon,
    shapes: Mapping[str, TableShape],
    *,
    prefix: str,
    text_chars: int,
) -> dict[str, list[dict[str, str]]]:
    """Složí tabulky EDA s tokeny částí a targety BHC bez čtení či zápisu souborů.

    Returns:
        Nové tabulky s kanárkem a sloupci v pořadí manifestu.

    Raises:
        InvalidInputError: Plány, pokrytí, prefix, lexikon nebo manifest jsou neplatné.
    """
    corpus = corpus_tables(plans, notes, codes)
    corpus["discharge"] = section_tokens(corpus["discharge"], lexicon, prefix)
    # Target má nést token, aby kanárek zachytil i výpis targetu jediné zprávy.
    corpus["mimic-iv-bhc"] = bhc_rows(plans, corpus["discharge"], lexicon)
    # Úplná validace před prvním zápisem brání napůl zapsanému adresáři při odmítnutí.
    return sentinel_tables(corpus, shapes, prefix, text_chars)
