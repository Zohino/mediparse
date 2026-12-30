"""Ruční orákulum sestavení řádku podle S76."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

from mediparse.domain.assertion import AssertionStatus
from mediparse.domain.extraction_entity import Entity
from mediparse.domain.extraction_scope import EntityClass
from mediparse.domain.gazetteer_search import GazetteerSearch
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.mention_span import MentionSpan
from mediparse.domain.note_sections import section_spans
from mediparse.domain.note_slots import NoteSlot, SlotRules
from mediparse.infrastructure.assertion_rules_file import load_assertion_rules
from mediparse.infrastructure.extraction_config import (
    load_entity_selection,
    load_extraction_categories,
)
from tests.note_slots_support import EXPECTED, TEXT
from tests.section_support import REPOSITORY_LEXICON
from tests.support import (
    REPOSITORY_ASSERTION_RULES,
    REPOSITORY_ENTITY_SELECTION,
    REPOSITORY_EXTRACTION_CATEGORIES,
)

if TYPE_CHECKING:
    from mediparse.domain.gazetteer import Gazetteer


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
        selection=load_entity_selection(REPOSITORY_ENTITY_SELECTION),
        assertion=load_assertion_rules(REPOSITORY_ASSERTION_RULES),
    )


def test_slots_of_note(gazetteer: Gazetteer) -> None:
    """Kategorie, stavy a výběr odpovídají ručnímu orákulu T1."""
    terms = GazetteerSearch(gazetteer).mentions(TEXT)
    slots = slot_rules(gazetteer).slots("synthetic-note-a", TEXT, terms, terms)
    assert [
        (slot.category, *slot.entity, slot.status, slot.selected) for slot in slots
    ] == EXPECTED


@pytest.mark.parametrize(
    ("field", "update", "message"),
    [
        (
            "assertion",
            {"family_sections": ("famly_history",)},
            "Rodinné oddíly jsou mimo lexikon: famly_history",
        ),
        (
            "selection",
            {"entities": {EntityClass.DIAGNOSES: ("unknown",)}},
            "Vybrané entity jsou mimo slovník: diagnoses/unknown",
        ),
    ],
)
def test_invalid_rules_rejected(
    gazetteer: Gazetteer, field: str, update: dict[str, object], message: str
) -> None:
    """Neznámý oddíl i vybraná entita zastaví složení pravidel."""
    rules = slot_rules(gazetteer)
    with pytest.raises(InvalidInputError, match=message):
        replace(rules, **{field: getattr(rules, field).model_copy(update=update)})


def test_slot_at_body_start(gazetteer: Gazetteer) -> None:
    """Zmínka hned za dvojtečkou patří do těla alergií."""
    text = "Allergies:aspirin"
    terms = GazetteerSearch(gazetteer).mentions(text)
    assert slot_rules(gazetteer).slots("synthetic-note-a", text, terms, terms) == (
        NoteSlot(
            "synthetic-note-a",
            "allergies",
            Entity(EntityClass.DRUGS, "aspirin"),
            AssertionStatus.AFFIRMED,
            selected=True,
        ),
    )


def test_header_mention_has_no_slot(gazetteer: Gazetteer) -> None:
    """Zmínka mimo těla oddílů nevyžaduje nalezený oddíl."""
    terms = (MentionSpan(0, 9),)
    assert (
        slot_rules(gazetteer).slots(
            "synthetic-note-a", "Allergies:\naspirin", terms, terms
        )
        == ()
    )


def test_body_end_is_outside_section() -> None:
    """Konec těla je vyloučený z polootevřeného intervalu."""
    span = section_spans("synthetic-note-a", "Allergies:aspirin", REPOSITORY_LEXICON)[0]
    assert not span.contains(span.body_end)


def test_excluded_section_keeps_other_statuses(gazetteer: Gazetteer) -> None:
    """Vynechání závěru zachová nejistou zmínku i stav okolního diabetu."""
    text = (
        "Brief Hospital Course:\nPossible COPD. Patient with diabetes.\n\n"
        "Discharge Diagnosis:\nCOPD. Sepsis.\n"
    )
    terms = GazetteerSearch(gazetteer).mentions(text)
    rules = slot_rules(gazetteer)
    assert {
        slot.entity.key: slot.status for slot in rules.slots("a", text, terms, terms)
    } == {
        "copd": AssertionStatus.AFFIRMED,
        "diabetes": AssertionStatus.AFFIRMED,
        "sepsis": AssertionStatus.AFFIRMED,
    }
    stripped = replace(rules, excluded_sections=frozenset({"discharge_diagnosis"}))
    assert {
        slot.entity.key: slot.status for slot in stripped.slots("a", text, terms, terms)
    } == {"copd": AssertionStatus.UNCERTAIN, "diabetes": AssertionStatus.AFFIRMED}
