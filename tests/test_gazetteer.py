"""Orákulum přiřazení synonym a invarianty gazetteeru."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING

import pytest

from mediparse.domain.extraction_entity import Entity
from mediparse.domain.extraction_scope import EntityClass
from mediparse.domain.gazetteer import Gazetteer
from mediparse.domain.inputs import InvalidInputError
from mediparse.infrastructure.gazetteer_file import load_gazetteer
from tests.reference_support import reference_rules
from tests.support import REPOSITORY_DIAGNOSIS_CANDIDATES, REPOSITORY_EXTRACTION_TERMS

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture(scope="module")
def gazetteer() -> Gazetteer:
    """Načte veřejný slovník.

    Returns:
        Gazetteer nad skutečnými configy.
    """
    return load_gazetteer(REPOSITORY_EXTRACTION_TERMS, REPOSITORY_DIAGNOSIS_CANDIDATES)


@pytest.mark.parametrize(
    ("mention", "expected"),
    [
        ("T2DM", {("diagnoses", "diabetes")}),
        ("t2dm", {("diagnoses", "diabetes")}),
        ("DM2", {("diagnoses", "diabetes")}),
        ("Afib", {("diagnoses", "atrial_fibrillation")}),
        ("PAF", {("diagnoses", "atrial_fibrillation")}),
        ("a fib", {("diagnoses", "atrial_fibrillation")}),
        ("PNA", {("diagnoses", "pneumonia")}),
        ("chronic obstructive lung disease", {("diagnoses", "copd")}),
        ("Chronic  Kidney\nDisease", {("diagnoses", "ckd")}),
        ("CRI", {("diagnoses", "ckd")}),
        ("HTN", {("diagnoses", "98")}),
        ("hypertension", {("diagnoses", "98")}),
        ("Pulmonary Hypertension", {("diagnoses", "103")}),
        ("SOB", {("symptoms", "R06")}),
        ("Dyspnoea", {("symptoms", "R06")}),
        ("DNR", {("health_factors", "dnr")}),
        ("chemotherapy", {("procedures", "224"), ("health_factors", "chemotherapy")}),
        ("htn", set()),
        ("sob", set()),
        ("pneumonia of unknown origin", set()),
    ],
)
def test_entities_of(
    gazetteer: Gazetteer, mention: str, expected: set[tuple[str, str]]
) -> None:
    """Převod dodržuje přesnou shodu, velikost zkratek a varianty pětice."""
    assert gazetteer.entities_of(mention) == {
        Entity(EntityClass(cls), key) for cls, key in expected
    }


def test_coverage(gazetteer: Gazetteer) -> None:
    """Počty a množina kandidátů odpovídají nezávislé referenci."""
    assert gazetteer.entities == reference_rules().candidates
    assert len(gazetteer.entities) == 436
    assert len(gazetteer.phrases) == 1932
    assert len(gazetteer.acronyms) == 112


@pytest.mark.parametrize(
    ("path", "section", "entity_class"),
    [(REPOSITORY_EXTRACTION_TERMS, cls.value, cls) for cls in EntityClass]
    + [(REPOSITORY_DIAGNOSIS_CANDIDATES, "candidates", EntityClass.DIAGNOSES)],
)
def test_all_config_terms(
    gazetteer: Gazetteer, path: Path, section: str, entity_class: EntityClass
) -> None:
    """Každý surový výraz vrací svou entitu bez závislosti na loaderu."""
    for key, names in json.loads(path.read_text(encoding="utf-8"))[section].items():
        for field in ("keywords_en", "acronyms_en", "variants_en"):
            for term in names.get(field, []):
                assert Entity(entity_class, key) in gazetteer.entities_of(term)


@pytest.mark.parametrize(
    ("kind", "term"),
    [
        ("phrases", ""),
        ("phrases", "Foo"),
        ("phrases", "foo "),
        ("phrases", "-foo"),
        ("phrases", "foo-"),
        ("acronyms", ""),
        ("acronyms", "abc"),
        ("acronyms", "A B"),
        ("acronyms", "-AB"),
        ("acronyms", "AB-"),
    ],
)
def test_invalid_term(kind: str, term: str) -> None:
    """Vadný výraz je odmítnut s jeho repr v hlášce."""
    maps = {"phrases": {}, "acronyms": {}}
    maps[kind][term] = frozenset({Entity(EntityClass.DIAGNOSES, "a")})
    with pytest.raises(InvalidInputError, match=re.escape(repr(term))):
        Gazetteer(**maps)


@pytest.mark.parametrize("collision", ["phrase", "cross-class", "acronyms"])
def test_reference_collision(collision: str) -> None:
    """Různé entity jedné tabulky nesmějí sdílet výraz ani různou velikost."""
    first = Entity(EntityClass.DIAGNOSES, "a")
    second = Entity(
        EntityClass.SYMPTOMS if collision == "cross-class" else EntityClass.DIAGNOSES,
        "b",
    )
    phrases = {} if collision == "acronyms" else {"abc": frozenset({first})}
    acronyms = {}
    if collision == "phrase":
        phrases["abc"] |= {second}
    else:
        acronyms["ABC"] = frozenset({second})
        if collision == "acronyms":
            acronyms["Abc"] = frozenset({first})
    with pytest.raises(
        InvalidInputError,
        match=re.escape(
            repr(
                "abc"
                if collision == "phrase"
                else "Abc"
                if collision == "acronyms"
                else "ABC"
            )
        ),
    ):
        Gazetteer(phrases=phrases, acronyms=acronyms)


@pytest.mark.parametrize("other_class", [EntityClass.DIAGNOSES, EntityClass.PROCEDURES])
def test_shared_term_allowed(other_class: EntityClass) -> None:
    """Shoda téže entity i různých tabulek je povolena."""
    diagnosis = Entity(EntityClass.DIAGNOSES, "a")
    other = Entity(other_class, "a")
    gazetteer = Gazetteer(
        phrases={"abc": frozenset({diagnosis, other})},
        acronyms={"ABC": frozenset({diagnosis})},
    )
    assert gazetteer.entities_of("ABC") == {diagnosis, other}


@pytest.mark.parametrize(
    "diagnosis", ["diabetes", "copd", "ckd", "pneumonia", "atrial_fibrillation"]
)
def test_missing_variants(tmp_path: Path, diagnosis: str) -> None:
    """Překlep pole variant pětice nesmí potichu ochudit slovník."""
    data = json.loads(REPOSITORY_DIAGNOSIS_CANDIDATES.read_text())
    del data["candidates"][diagnosis]["variants_en"]
    path = tmp_path / "candidates.json"
    path.write_text(json.dumps(data))
    with pytest.raises(InvalidInputError, match=diagnosis):
        load_gazetteer(REPOSITORY_EXTRACTION_TERMS, path)
