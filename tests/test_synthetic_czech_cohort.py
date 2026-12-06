"""Česká varianta smoketestu vybírá zprávy podle hotové kohorty."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.input_note import InputNote
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.language import Language
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.infrastructure.note_table import ParquetNoteTable
from mediparse.synthetic.application.czech_cohort import CzechCohort
from mediparse.synthetic.entrypoints.czech_cohort import CzechCohortPaths, run
from tests.support import mark_synthetic

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def cohort_paths(tmp_path: Path) -> CzechCohortPaths:
    """Připraví dva vybrané pacienty a tři nezávislé české texty.

    Returns:
        Syntetické vstupy a cílová cesta české kohorty.
    """
    mark_synthetic(tmp_path)
    paths = CzechCohortPaths(
        cohort=tmp_path / "cohort.parquet",
        czech=tmp_path / "czech.parquet",
        output=tmp_path / "cohort-cs.parquet",
    )
    ParquetNoteTable(paths.cohort).write([
        InputNote("2-DS-1", 2, Language.EN, "English two", frozenset({Diagnosis.CKD})),
        InputNote(
            "1-DS-1", 1, Language.EN, "English one", frozenset({Diagnosis.DIABETES})
        ),
    ])
    ParquetNoteTable(paths.czech).write([
        InputNote("1-DS-1", 1, Language.CS, "První česká věta.", frozenset()),
        InputNote(
            "3-DS-1",
            3,
            Language.CS,
            "Nevybraná česká věta.",
            frozenset({Diagnosis.PNEUMONIA}),
        ),
        InputNote("2-DS-1", 2, Language.CS, "Druhá česká věta.", frozenset()),
    ])
    return paths


def test_czech_cohort_preserves_selection_order_and_labels(
    cohort_paths: CzechCohortPaths,
) -> None:
    """Text a jazyk jsou české, identita, výběr, pořadí a labely patří kohortě."""
    assert run(paths=cohort_paths, environ={"CODEX_THREAD_ID": "test"}) is ExitCode.OK
    assert ParquetNoteTable(cohort_paths.output).read() == (
        InputNote(
            "2-DS-1", 2, Language.CS, "Druhá česká věta.", frozenset({Diagnosis.CKD})
        ),
        InputNote(
            "1-DS-1",
            1,
            Language.CS,
            "První česká věta.",
            frozenset({Diagnosis.DIABETES}),
        ),
    )


def test_czech_cohort_rejects_missing_counterpart(
    cohort_paths: CzechCohortPaths,
) -> None:
    """Chybějící český protějšek je doménová chyba bez identifikátoru zprávy."""
    with pytest.raises(
        InvalidInputError, match="Česká syntetika neobsahuje protějšek"
    ) as error:
        CzechCohort(
            source=ParquetNoteTable(cohort_paths.cohort),
            texts={"1-DS-1": "První česká věta."},
            sink=ParquetNoteTable(cohort_paths.output),
        ).run()
    assert "2-DS-1" not in str(error.value)
