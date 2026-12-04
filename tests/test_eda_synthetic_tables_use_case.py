"""Use case EDA zapíše všechny tabulky a nakonec značku."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING
from unittest.mock import Mock, call

from mediparse.domain.language import Language
from mediparse.domain.synthetic_marker import SyntheticMarker
from mediparse.infrastructure.diagnosis_candidates_file import load_diagnosis_codes
from mediparse.infrastructure.input_corpus_rule import load_input_corpus_rule
from mediparse.infrastructure.mimic_inventory import read_manifest
from mediparse.infrastructure.section_lexicon_config import load_section_lexicon
from mediparse.synthetic.application.eda_synthetic_tables import EdaSyntheticExport
from mediparse.synthetic.domain.synthetic_mimic import input_notes, synthetic_mimic_rows
from mediparse.synthetic.infrastructure.synthetic_corpus import CorpusDirectory
from tests.support import (
    REPOSITORY_CORPUS,
    REPOSITORY_DIAGNOSIS_CANDIDATES,
    REPOSITORY_INPUT_CORPUS,
    REPOSITORY_MIMIC_MANIFEST,
    REPOSITORY_SECTION_HEADERS,
)

if TYPE_CHECKING:
    import pytest

    from mediparse.synthetic.domain.note_plan import NotePlan


def test_writes_all_tables_then_marks_with_prefix(
    caplog: pytest.LogCaptureFixture,
    repository_plans: tuple[NotePlan, ...],
) -> None:
    """Každá tabulka dostane sloupce manifestu, značka nese prefix a počet zpráv."""
    caplog.set_level(logging.INFO)
    plans, smoketest, tables = Mock(), Mock(), Mock(target="out")
    plans.load.return_value = repository_plans
    shapes = read_manifest(REPOSITORY_MIMIC_MANIFEST)
    codes = load_diagnosis_codes(REPOSITORY_DIAGNOSIS_CANDIDATES)
    source = synthetic_mimic_rows(
        input_notes(
            repository_plans,
            CorpusDirectory(REPOSITORY_CORPUS).notes(Language.EN),
            Language.EN,
        ),
        codes,
        shapes,
    )
    smoketest.read.side_effect = lambda table, _columns: source[table]
    marker = SyntheticMarker(prefix="canary", rows=len(source["discharge"]))

    EdaSyntheticExport(plans, smoketest, tables).run(
        codes,
        load_section_lexicon(REPOSITORY_SECTION_HEADERS),
        shapes,
        prefix="canary",
        text_chars=load_input_corpus_rule(REPOSITORY_INPUT_CORPUS).min_chars,
    )

    assert smoketest.read.call_args_list == [
        call("discharge", shapes["discharge"].columns),
        call("diagnoses_icd", shapes["diagnoses_icd"].columns),
    ]
    assert [(item.args[0], item.args[1]) for item in tables.write.call_args_list] == [
        (table, shape.columns) for table, shape in shapes.items()
    ]
    tables.mark.assert_called_once_with(marker)
    assert tables.method_calls[-1] == call.mark(marker)
    assert f"{len(shapes)} syntetických tabulek v out" in caplog.messages
