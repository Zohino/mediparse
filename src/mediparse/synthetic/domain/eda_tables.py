"""Čisté skládání tabulek EDA z korpusu syntetických zpráv."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from mediparse.synthetic.domain.corpus_tables import corpus_tables
from mediparse.synthetic.domain.synthetic_bhc import bhc_rows
from mediparse.synthetic.domain.synthetic_sentinel import (
    section_tokens,
    sentinel_tables,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from mediparse.domain.icd import DiagnosisCodes
    from mediparse.domain.mimic_table import TableShape
    from mediparse.domain.section_headers import SectionLexicon
    from mediparse.synthetic.domain.note_plan import NotePlan


@dataclass(frozen=True)
class EdaInputs:
    """Vstupní korpus pro tabulky EDA."""

    plans: Sequence[NotePlan]
    discharge: Sequence[Mapping[str, str]]
    diagnoses: Sequence[Mapping[str, str]]
    codes: DiagnosisCodes
    lexicon: SectionLexicon


def eda_tables(
    inputs: EdaInputs,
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
    corpus = corpus_tables(
        inputs.plans, inputs.discharge, inputs.diagnoses, inputs.codes
    )
    corpus["discharge"] = section_tokens(corpus["discharge"], inputs.lexicon, prefix)
    # Target má nést token, aby kanárek zachytil i výpis targetu jediné zprávy.
    corpus["mimic-iv-bhc"] = bhc_rows(inputs.plans, corpus["discharge"], inputs.lexicon)
    # Úplná validace před prvním zápisem brání napůl zapsanému adresáři při odmítnutí.
    return sentinel_tables(corpus, shapes, prefix, text_chars)
