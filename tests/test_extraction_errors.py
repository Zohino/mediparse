"""Ruční orákulum priorit příčin chyb extrakce."""

from __future__ import annotations

import pytest

from mediparse.domain.assertion import AssertionStatus
from mediparse.domain.extraction_entity import Entity
from mediparse.domain.extraction_errors import PairEvidence, cause_of
from mediparse.domain.extraction_scope import EntityClass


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
