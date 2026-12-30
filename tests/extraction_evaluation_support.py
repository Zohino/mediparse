"""Ruční tabulka dvojic pro evaluaci S78 a kontrakt s R."""

from typing import Final

from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.extraction_entity import Entity
from mediparse.domain.extraction_evaluation import (
    CategoryAgreement,
    CodingEra,
    EntityAgreement,
    Overlap,
    PairCount,
    entity_agreements,
    method_overlaps,
    summarize_agreements,
)
from mediparse.domain.extraction_scope import EntityClass
from tests.text_table_gap_support import repository_categories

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


def evaluation_tables() -> tuple[
    list[CategoryAgreement], list[EntityAgreement], list[Overlap]
]:
    """Doplní nulové diagnózy pětice a vrátí doménové tabulky kontraktu.

    Returns:
        Souhrny, entity a průniky ručního příkladu T3.
    """
    categories = repository_categories()
    candidates = {COPD, SEPSIS} | {
        Entity(EntityClass.DIAGNOSES, diagnosis) for diagnosis in Diagnosis
    }
    entities = entity_agreements(PAIRS, METHODS, candidates, categories, {COPD})
    return (
        summarize_agreements(entities),
        entities,
        method_overlaps(PAIRS, METHODS[:2], categories, {COPD}),
    )
