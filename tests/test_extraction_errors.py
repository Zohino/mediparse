"""Ruční orákulum priorit příčin chyb extrakce."""

from __future__ import annotations

from pathlib import Path

import pyarrow.parquet as pq
import pytest

from mediparse.domain.assertion import AssertionStatus
from mediparse.domain.extraction_entity import Entity
from mediparse.domain.extraction_errors import PairEvidence, cause_of, error_counts
from mediparse.domain.extraction_scope import EntityClass
from mediparse.domain.inputs import InvalidInputError
from mediparse.infrastructure.extraction_errors_table import (
    CUES_SCHEMA,
    ERRORS_SCHEMA,
    EXPRESSIONS_SCHEMA,
    ParquetErrorCues,
    ParquetErrorExpressions,
    ParquetExtractionErrors,
)
from tests.extraction_errors_support import error_tables


@pytest.mark.parametrize(
    ("inputs", "expected"),
    [
        ((True, False, "uncertain", "uncertain", False, True), "uncertain"),
        ((True, True, "affirmed", "affirmed", True, True), "contradicted"),
        ((True, True, "affirmed", "affirmed", True, False), "other_category"),
        ((True, True, "affirmed", "affirmed", False, False), "unexplained"),
        ((False, False, "affirmed", "affirmed", True, False), "model_missed"),
        ((False, False, None, "affirmed", True, False), "other_category"),
        ((False, False, "negated", "negated", False, True), "negated"),
        (
            (False, False, "family_history", "family_history", False, False),
            "family_history",
        ),
        ((False, False, "hypothetical", "hypothetical", False, False), "hypothetical"),
        ((False, False, None, None, False, False), "no_term"),
    ],
)
def test_cause_of(
    inputs: tuple[bool, bool, str | None, str | None, bool, bool], expected: str
) -> None:
    """První použitelná příčina odpovídá tabulce návrhu včetně souběhů."""
    found, affirmed, here, strongest, elsewhere, negated = inputs
    pair = PairEvidence(
        "diagnoses",
        Entity(EntityClass.DIAGNOSES, "copd"),
        frozenset({"stanza-i2b2"}) if found else frozenset(),
        frozenset({"stanza-i2b2"}) if affirmed else frozenset(),
        coded=True,
        strongest=AssertionStatus(strongest) if strongest else None,
        here=AssertionStatus(here) if here else None,
        counted_elsewhere=elsewhere,
        negated=negated,
        pairs=1,
    )
    assert cause_of(pair, "stanza-i2b2") == expected


def test_contract_fixtures_match_writers(tmp_path: Path) -> None:
    """Tři kontrakty R odpovídají zapisovačům nad ručními daty T4."""
    errors, expressions, cues = error_tables()
    ParquetExtractionErrors(tmp_path / "extraction_errors.parquet").write(errors)
    ParquetErrorExpressions(tmp_path / "extraction_error_expressions.parquet").write(
        expressions
    )
    ParquetErrorCues(tmp_path / "extraction_error_cues.parquet").write(cues)
    for name, schema in (
        ("errors", ERRORS_SCHEMA),
        ("error_expressions", EXPRESSIONS_SCHEMA),
        ("error_cues", CUES_SCHEMA),
    ):
        path = tmp_path / f"extraction_{name}.parquet"
        assert (
            path.read_bytes()
            == (Path(__file__).parent / "fixtures/contracts" / path.name).read_bytes()
        )
        assert pq.read_schema(path) == schema


def test_error_counts_add_pairs_and_skip_only_missing_method() -> None:
    """Dvě skupiny dávají pravidlům pět FP a poslední cestě dvě FP."""
    entity = Entity(EntityClass.DIAGNOSES, "copd")
    pairs = [
        PairEvidence(
            "diagnoses",
            entity,
            methods,
            methods,
            coded=False,
            strongest=AssertionStatus.AFFIRMED,
            here=AssertionStatus.AFFIRMED,
            counted_elsewhere=False,
            negated=False,
            pairs=count,
        )
        for methods, count in (
            (frozenset({"rules", "clinical-mobilebert"}), 2),
            (frozenset({"rules"}), 3),
        )
    ]
    rows = error_counts(
        pairs, ("rules", "stanza-i2b2", "clinical-mobilebert"), {entity}
    )
    assert [(row.method, row.outcome, row.cause, row.pairs) for row in rows] == [
        ("clinical-mobilebert", "fp", "unexplained", 2),
        ("rules", "fp", "unexplained", 5),
    ]


@pytest.mark.parametrize(
    ("here", "found"),
    [
        ("uncertain", frozenset()),
        ("affirmed", frozenset({"rules"})),
        (None, frozenset({"stanza-i2b2"})),
    ],
)
def test_error_counts_refuse_each_inconsistent_evidence(
    here: str | None, found: frozenset[str]
) -> None:
    """Každá samostatně porušená pojistka zastaví rozbor."""
    entity = Entity(EntityClass.DIAGNOSES, "copd")
    pair = PairEvidence(
        "diagnoses",
        entity,
        found,
        frozenset(),
        coded=True,
        strongest=AssertionStatus(here) if here else None,
        here=AssertionStatus(here) if here else None,
        counted_elsewhere=False,
        negated=False,
        pairs=1,
    )
    with pytest.raises(InvalidInputError, match="Zmínky neodpovídají nálezům pravidel"):
        error_counts([pair], ("rules", "stanza-i2b2"), {entity})
