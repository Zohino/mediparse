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


def test_evidence_of_note(gazetteer: Gazetteer) -> None:
    """Doklady uchovají všechny tři stavy COPD i jiné kategorie aspirinu."""
    terms = GazetteerSearch(gazetteer).mentions(TEXT)
    rows = slot_rules(gazetteer).evidence("synthetic-note-a", TEXT, terms)
    copd = [row for row in rows if row.entity.key == "copd"]
    assert {(row.category, row.status, row.cue, row.expression) for row in copd} == {
        ("diagnoses", "uncertain", "possible", "COPD"),
        ("diagnoses", "affirmed", None, "COPD"),
        ("diagnoses", "negated", "no", "COPD"),
    }
    assert len(copd) == 3
    assert [row.category for row in rows if row.entity.key == "aspirin"] == [
        "allergies",
        "home_medications",
    ]
    assert [
        (row.category, row.status) for row in rows if row.expression == "chest pain"
    ] == [("symptoms", "hypothetical")]


def test_shared_expression_has_stable_evidence_order(
    gazetteer: Gazetteer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pořadí dokladů nezávisí na pořadí entit vrácených slovníkem."""
    entities = (
        Entity(EntityClass.PROCEDURES, "224"),
        Entity(EntityClass.HEALTH_FACTORS, "chemotherapy"),
    )
    monkeypatch.setattr(
        type(gazetteer), "entities_of", lambda _self, _mention: entities
    )
    text = "He received chemotherapy."
    terms = GazetteerSearch(gazetteer).mentions(text)
    assert [
        row.category for row in slot_rules(gazetteer).evidence("synthetic", text, terms)
    ] == ["health_factors", "procedures"]


def test_repeated_evidence_keeps_first_position(gazetteer: Gazetteer) -> None:
    """Opakovaný stejný doklad má počet dva a první pozici od nuly."""
    text = "COPD. COPD."
    rows = slot_rules(gazetteer).evidence(
        "synthetic", text, GazetteerSearch(gazetteer).mentions(text)
    )
    assert len(rows) == 1
    assert (rows[0].mentions, rows[0].start) == (2, 0)
