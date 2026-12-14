"""Načtení sdílené konfigurace vstupního korpusu z JSON."""

from __future__ import annotations

from pathlib import Path

from mediparse.domain.cohort import InputCorpusRule
from mediparse.infrastructure.input_file import parse_config_file

CORPUS_RULE_PATH = Path("config/input_corpus.json")


def load_input_corpus_rule(path: Path) -> InputCorpusRule:
    """Přečte a validuje pravidlo vstupního korpusu.

    Returns:
        Pravidlo se striktně celočíselným prahem délky.

    Raises:
        InvalidInputError: Soubor nelze přečíst nebo neodpovídá schématu.
    """
    return parse_config_file(path, InputCorpusRule.model_validate_json)
