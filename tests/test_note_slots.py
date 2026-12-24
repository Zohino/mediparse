"""Ruční orákulum sestavení řádku podle S76."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Final

import pytest

from mediparse.domain.extraction_scope import EntityClass
from mediparse.domain.gazetteer_search import GazetteerSearch
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.note_slots import SlotRules
from mediparse.infrastructure.assertion_rules_file import load_assertion_rules
from mediparse.infrastructure.extraction_config import (
    load_entity_selection,
    load_extraction_categories,
)
from tests.section_support import REPOSITORY_LEXICON
from tests.support import (
    REPOSITORY,
    REPOSITORY_ASSERTION_RULES,
    REPOSITORY_EXTRACTION_CATEGORIES,
)

if TYPE_CHECKING:
    from mediparse.domain.gazetteer import Gazetteer

TEXT: Final = """Allergies:
aspirin

Attending: ___

History of Present Illness:
Patient with diabetes. No pneumonia. Possible atrial fibrillation. Possible COPD.

Family History:
Father had sepsis.

Medications on Admission:
1. aspirin
2. magnesium citrate

Brief Hospital Course:
COPD was treated. Sepsis resolved with antibiotics. Return for chest pain. He received heparin and magnesium citrate. He was intubated. Possible diabetes. No COPD.
"""
EXPECTED: Final = [
    ("allergies", "drugs", "aspirin", "affirmed", True),
    ("diagnoses", "diagnoses", "atrial_fibrillation", "uncertain", True),
    ("diagnoses", "diagnoses", "copd", "affirmed", True),
    ("diagnoses", "diagnoses", "diabetes", "affirmed", True),
    ("diagnoses", "diagnoses", "sepsis", "affirmed", False),
    ("home_medications", "drugs", "aspirin", "affirmed", True),
    ("home_medications", "drugs", "magnesium citrate", "affirmed", True),
    ("hospital_medications", "drugs", "heparin", "affirmed", True),
    ("hospital_medications", "drugs", "magnesium citrate", "affirmed", False),
    ("procedures", "procedures", "216", "affirmed", True),
]


def slot_rules(gazetteer: Gazetteer) -> SlotRules:
    """Složí pravidla z configů repa.

    Returns:
        Pravidla pro konstruovaný text.
    """
    return SlotRules(
        gazetteer=gazetteer,
        lexicon=REPOSITORY_LEXICON,
        categories=load_extraction_categories(
            REPOSITORY_EXTRACTION_CATEGORIES, REPOSITORY_LEXICON
        ),
        selection=load_entity_selection(REPOSITORY / "config/extraction_entities.json"),
        assertion=load_assertion_rules(REPOSITORY_ASSERTION_RULES),
    )


def test_slots_of_note(gazetteer: Gazetteer) -> None:
    """Kategorie, stavy a výběr odpovídají ručnímu orákulu T1."""
    slots = slot_rules(gazetteer).slots(
        "synthetic-note-a", TEXT, GazetteerSearch(gazetteer).mentions(TEXT)
    )
    assert [
        (slot.category, *slot.entity, slot.status, slot.selected) for slot in slots
    ] == EXPECTED


@pytest.mark.parametrize("problem", ["famly_history", "unknown"])
def test_invalid_rules_rejected(gazetteer: Gazetteer, problem: str) -> None:
    """Neznámý oddíl i vybraná entita zastaví složení pravidel."""
    rules = slot_rules(gazetteer)
    changes = (
        {
            "assertion": rules.assertion.model_copy(
                update={"family_sections": (problem,)}
            )
        }
        if problem == "famly_history"
        else {
            "selection": rules.selection.model_copy(
                update={
                    "entities": rules.selection.entities
                    | {EntityClass.DIAGNOSES: (problem,)}
                }
            )
        }
    )
    with pytest.raises(InvalidInputError, match=problem):
        replace(rules, **changes)
