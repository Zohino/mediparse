"""Use case EDA zapíše všechny tabulky a nakonec značku."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING
from unittest.mock import Mock, call

from mediparse.domain.language import Language
from mediparse.domain.synthetic_marker import SyntheticMarker
from mediparse.infrastructure.diagnosis_candidates_file import load_diagnosis_codes
from mediparse.infrastructure.input_corpus_rule import (
    CORPUS_RULE_PATH,
    load_input_corpus_rule,
)
from mediparse.infrastructure.mimic_inventory import read_manifest
from mediparse.infrastructure.section_lexicon_config import (
    SECTION_LEXICON_PATH,
    load_section_lexicon,
)
from mediparse.synthetic.application.eda_synthetic_tables import EdaSyntheticExport
from mediparse.synthetic.infrastructure.plans_file import PLANS_PATH, PlansFile
from mediparse.synthetic.infrastructure.synthetic_corpus import CorpusDirectory
from tests.support import (
    REPOSITORY,
    REPOSITORY_CORPUS,
    REPOSITORY_DIAGNOSIS_CANDIDATES,
    REPOSITORY_MIMIC_MANIFEST,
)

if TYPE_CHECKING:
    import pytest


def test_writes_all_tables_then_marks_with_prefix(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Každá tabulka dostane sloupce manifestu, značka nese prefix a počet zpráv."""
    caplog.set_level(logging.INFO)
    plans, corpus, tables = Mock(), Mock(), Mock(target="out")
    plans.load.return_value = PlansFile(REPOSITORY / PLANS_PATH).load()
    corpus.notes.return_value = CorpusDirectory(REPOSITORY_CORPUS).notes(Language.EN)
    shapes = read_manifest(REPOSITORY_MIMIC_MANIFEST)

    EdaSyntheticExport(plans, corpus, tables).run(
        load_diagnosis_codes(REPOSITORY_DIAGNOSIS_CANDIDATES),
        load_section_lexicon(REPOSITORY / SECTION_LEXICON_PATH),
        shapes,
        prefix="canary",
        text_chars=load_input_corpus_rule(REPOSITORY / CORPUS_RULE_PATH).min_chars,
    )

    assert [(item.args[0], item.args[1]) for item in tables.write.call_args_list] == [
        (table, shape.columns) for table, shape in shapes.items()
    ]
    tables.mark.assert_called_once_with(
        SyntheticMarker(prefix="canary", rows=len(corpus.notes.return_value))
    )
    assert tables.method_calls[-1] == call.mark(
        SyntheticMarker(prefix="canary", rows=len(corpus.notes.return_value))
    )
    assert f"{len(shapes)} syntetických tabulek v out" in caplog.messages
