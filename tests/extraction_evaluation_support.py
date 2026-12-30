"""Ruční tabulka dvojic pro evaluaci S78 a kontrakt s R."""

from typing import Final

from mediparse.domain.extraction_entity import Entity
from mediparse.domain.extraction_evaluation import CodingEra, PairCount
from mediparse.domain.extraction_scope import EntityClass

METHODS: Final = ("rules", "stanza-i2b2", "rules-strip")
COPD: Final = Entity(EntityClass.DIAGNOSES, "copd")
SEPSIS: Final = Entity(EntityClass.DIAGNOSES, "sepsis")
PAIRS: Final = [
    PairCount(
        "diagnoses",
        COPD,
        CodingEra.ICD9,
        frozenset(METHODS),
        frozenset(METHODS),
        coded=True,
        pairs=6,
    ),
    PairCount(
        "diagnoses",
        COPD,
        CodingEra.ICD9,
        frozenset({"rules"}),
        frozenset(),
        coded=False,
        pairs=2,
    ),
    PairCount(
        "diagnoses",
        COPD,
        CodingEra.ICD10,
        frozenset(METHODS[:2]),
        frozenset({"rules"}),
        coded=True,
        pairs=1,
    ),
    PairCount(
        "diagnoses",
        COPD,
        CodingEra.ICD10,
        frozenset(),
        frozenset(),
        coded=True,
        pairs=3,
    ),
    PairCount(
        "diagnoses",
        COPD,
        CodingEra.OTHER,
        frozenset({"rules"}),
        frozenset({"rules"}),
        coded=False,
        pairs=1,
    ),
    PairCount(
        "diagnoses",
        SEPSIS,
        CodingEra.ICD10,
        frozenset(METHODS[:2]),
        frozenset(METHODS[:2]),
        coded=False,
        pairs=4,
    ),
]
