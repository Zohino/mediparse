"""Ruční orákulum zmínek, úplnost slovníku a invarianty překryvů."""

from __future__ import annotations

import re
from itertools import pairwise
from typing import TYPE_CHECKING

import pytest
from hypothesis import given
from hypothesis import strategies as st

from mediparse.domain.extraction_entity import Entity
from mediparse.domain.extraction_scope import EntityClass
from mediparse.domain.gazetteer import Gazetteer
from mediparse.domain.gazetteer_search import GazetteerSearch
from mediparse.domain.language import Language
from mediparse.domain.mention_span import MentionSpan
from mediparse.synthetic.infrastructure.synthetic_corpus import CorpusDirectory
from tests.support import REPOSITORY_CORPUS

if TYPE_CHECKING:
    from mediparse.synthetic.domain.note_plan import NotePlan


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "Diabetes insipidus; diabetes",
            [
                ("Diabetes insipidus", {("diagnoses", "51")}),
                ("diabetes", {("diagnoses", "diabetes")}),
            ],
        ),
        (
            "portal hypertension and HTN",
            [
                ("portal hypertension", {("diagnoses", "151")}),
                ("HTN", {("diagnoses", "98")}),
            ],
        ),
        (
            "chronic renal cell carcinoma",
            [("renal cell carcinoma", {("diagnoses", "33")})],
        ),
        (
            "Heparin\nSodium bicarbonate",
            [
                ("Heparin", {("drugs", "heparin")}),
                ("Sodium bicarbonate", {("drugs", "sodium bicarbonate")}),
            ],
        ),
        ("septic shock", [("septic shock", {("diagnoses", "sepsis")})]),
        ("HIV infection", [("HIV infection", {("diagnoses", "5")})]),
        (
            "long-term aspirin",
            [
                ("long-term aspirin", {("health_factors", "long_term_aspirin")}),
                ("aspirin", {("drugs", "aspirin")}),
            ],
        ),
        (
            "Robitussin DM",
            [("Robitussin DM", {("drugs", "guaifenesin-dextromethorphan")})],
        ),
        (
            "heparin induced thrombocytopenia",
            [("heparin induced thrombocytopenia", {("diagnoses", "62")})],
        ),
        (
            "atrial septal defect repair",
            [("atrial septal defect repair", {("procedures", "49")})],
        ),
        (
            "chemotherapy",
            [
                (
                    "chemotherapy",
                    {("health_factors", "chemotherapy"), ("procedures", "224")},
                )
            ],
        ),
        (
            "End-Stage Renal\nDisease",
            [("End-Stage Renal\nDisease", {("diagnoses", "ckd")})],
        ),
        (
            "end stage renal disease",
            [("end stage renal disease", {("diagnoses", "ckd")})],
        ),
        ("breast-cancer", [("breast-cancer", {("diagnoses", "24")})]),
        (
            "end  stage renal disease",
            [("end  stage renal disease", {("diagnoses", "ckd")})],
        ),
        ("Crohns disease", [("Crohns disease", {("diagnoses", "144")})]),
        (
            "no fever, denies chest pain. Mother: breast cancer",
            [
                ("fever", {("symptoms", "R50")}),
                ("chest pain", {("symptoms", "R07")}),
                ("breast cancer", {("diagnoses", "24")}),
            ],
        ),
        ("furosemide 40 mg daily", [("furosemide", {("drugs", "furosemide")})]),
        (
            "Ipratropium\nAlbuterol",
            [
                ("Ipratropium", {("drugs", "ipratropium")}),
                ("Albuterol", {("drugs", "albuterol")}),
            ],
        ),
        (
            "Oxycodone\n- Acetaminophen",
            [
                ("Oxycodone", {("drugs", "oxycodone")}),
                ("Acetaminophen", {("drugs", "acetaminophen")}),
            ],
        ),
        (
            "ipratropium albuterol",
            [("ipratropium albuterol", {("drugs", "ipratropium-albuterol")})],
        ),
        ("___COPD", [("COPD", {("diagnoses", "copd")})]),
        ("diabetes___", [("diabetes", {("diagnoses", "diabetes")})]),
        ("SOB", [("SOB", {("symptoms", "R06")})]),
        ("\u017fepsis", []),
        ("sob", []),
        ("SOBER", []),
        ("diabetes2", []),
        ("2diabetes", []),
        ("prediabetes", []),
        ("there is still disease", []),
        ("", []),
    ],
)
def test_mentions(
    gazetteer: Gazetteer,
    text: str,
    expected: list[tuple[str, set[tuple[str, str]]]],
) -> None:
    """Přesné úseky a entity odpovídají ručně přečteným příkladům briefu."""
    assert [
        (text[start:end], gazetteer.entities_of(text[start:end]))
        for start, end in GazetteerSearch(gazetteer).mentions(text)
    ] == [
        (mention, {Entity(EntityClass(cls), key) for cls, key in entities})
        for mention, entities in expected
    ]


def test_vocabulary_completeness(gazetteer: Gazetteer) -> None:
    """Každý původní výraz se najde v celé délce a má přiřazenou entitu."""
    search = GazetteerSearch(gazetteer)
    for term in (*gazetteer.phrases, *gazetteer.acronyms):
        text = f"zz {term} zz"
        assert MentionSpan(3, 3 + len(term)) in search.mentions(text), term
        assert gazetteer.entities_of(term)


def test_planned_mentions(
    gazetteer: Gazetteer, repository_plans: tuple[NotePlan, ...]
) -> None:
    """Syntetika zachová všechny plánované diagnózy včetně negací a rodiny."""
    notes = CorpusDirectory(REPOSITORY_CORPUS).notes(Language.EN)
    search = GazetteerSearch(gazetteer)
    statuses = set()
    for plan in repository_plans:
        text = notes[plan.note_id]
        entities = frozenset().union(
            *(
                gazetteer.entities_of(text[start:end])
                for start, end in search.mentions(text)
            )
        )
        for mention in plan.mentions:
            assert Entity(EntityClass.DIAGNOSES, mention.diagnosis) in entities
            statuses.add(mention.status)
    assert {"negated", "family_history"} <= statuses


@given(st.lists(st.sampled_from(["alpha", "beta", "gamma", "delta", "old", "x"])))
def test_overlap_invariants(words: list[str]) -> None:
    """Výběr zachová nejdelší diagnózy a nezávislé faktory zdravotního stavu."""
    gazetteer = Gazetteer(
        phrases={
            "alpha": frozenset({Entity(EntityClass.DIAGNOSES, "a")}),
            "alpha beta": frozenset({Entity(EntityClass.DIAGNOSES, "b")}),
            "beta gamma delta": frozenset({Entity(EntityClass.DIAGNOSES, "c")}),
            "old alpha": frozenset({Entity(EntityClass.HEALTH_FACTORS, "f")}),
        },
        acronyms={},
    )
    text = " ".join(words)
    spans = GazetteerSearch(gazetteer).mentions(text)
    diagnoses = [span for span in spans if text[span.start : span.end] != "old alpha"]
    assert spans == tuple(sorted(set(spans)))
    for left, right in pairwise(diagnoses):
        assert left.end <= right.start
    for term in ("alpha", "alpha beta", "beta gamma delta"):
        for match in re.finditer(r"(?=\b(" + term + r")\b)", text):
            start, end = match.span(1)
            assert any(
                span.start < end
                and start < span.end
                and span.end - span.start >= end - start
                for span in diagnoses
            )
    for match in re.finditer(r"(?=\b(old alpha)\b)", text):
        assert MentionSpan(*match.span(1)) in spans


@pytest.mark.parametrize(("kind", "term"), [("phrases", "alpha"), ("acronyms", "ABC")])
def test_empty_group(kind: str, term: str) -> None:
    """Prázdná skupina nevytváří prázdné úseky, ani při samotné zkratce."""
    maps = {"phrases": {}, "acronyms": {}}
    maps[kind][term] = frozenset({Entity(EntityClass.DIAGNOSES, "a")})
    assert GazetteerSearch(Gazetteer(**maps)).mentions(f"x {term} x") == (
        MentionSpan(2, 2 + len(term)),
    )


def test_equal_length_prefers_leftmost() -> None:
    """Při stejně dlouhém částečném překryvu zůstane první výraz zleva."""
    gazetteer = Gazetteer(
        phrases={
            "alpha beta": frozenset({Entity(EntityClass.DIAGNOSES, "a")}),
            "beta gamma": frozenset({Entity(EntityClass.DIAGNOSES, "b")}),
        },
        acronyms={},
    )
    assert GazetteerSearch(gazetteer).mentions("alpha beta gamma") == (
        MentionSpan(0, 10),
    )


def test_shortened_match_keeps_length_priority() -> None:
    """Zkrácený výraz soutěží délkou s ostatními čekajícími výrazy."""
    gazetteer = Gazetteer(
        phrases={
            term: frozenset({Entity(EntityClass.DIAGNOSES, term)})
            for term in (
                "alpha beta gamma delta",
                "alpha beta gamma",
                "gamma",
                "delta epsilon zeta eta theta",
            )
        },
        acronyms={},
    )
    assert GazetteerSearch(gazetteer).mentions(
        "alpha beta gamma delta epsilon zeta eta theta"
    ) == (MentionSpan(0, 16), MentionSpan(17, 45))
