"""Orákulum přiřazení synonym a invarianty gazetteeru."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING

import pytest

from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.extraction_entity import Entity
from mediparse.domain.extraction_scope import EntityClass
from mediparse.domain.gazetteer import Gazetteer
from mediparse.domain.inputs import InvalidInputError
from mediparse.infrastructure.gazetteer_file import load_gazetteer
from tests.support import REPOSITORY_DIAGNOSIS_CANDIDATES, REPOSITORY_EXTRACTION_TERMS

if TYPE_CHECKING:
    from pathlib import Path

    from mediparse.domain.extraction_reference import ReferenceRules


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
        ("end stage renal disease", {("diagnoses", "ckd")}),
        ("Crohns disease", {("diagnoses", "144")}),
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


def test_coverage(gazetteer: Gazetteer, rules: ReferenceRules) -> None:
    """Počty a množina kandidátů odpovídají nezávislé referenci."""
    assert gazetteer.entities == rules.candidates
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
        ("acronyms", "ÉF"),
    ],
)
def test_invalid_term(kind: str, term: str) -> None:
    """Vadný výraz je odmítnut s jeho repr v hlášce."""
    maps = {"phrases": {}, "acronyms": {}}
    maps[kind][term] = frozenset({Entity(EntityClass.DIAGNOSES, "a")})
    with pytest.raises(InvalidInputError, match=re.escape(repr(term))) as error:
        Gazetteer(**maps)
    assert "diagnoses/a" in str(error.value)


@pytest.mark.parametrize(
    ("first_kind", "first_term", "second_kind", "second_term", "second_class"),
    [
        ("phrases", "abc", "phrases", "abc", EntityClass.DIAGNOSES),
        ("phrases", "a-b", "phrases", "a b", EntityClass.DIAGNOSES),
        ("phrases", "abc", "acronyms", "ABC", EntityClass.SYMPTOMS),
        ("acronyms", "Abc", "acronyms", "ABC", EntityClass.DIAGNOSES),
    ],
)
def test_reference_collision(
    first_kind: str,
    first_term: str,
    second_kind: str,
    second_term: str,
    second_class: EntityClass,
) -> None:
    """Různé entity jedné tabulky nesmějí sdílet výraz ani různou velikost."""
    maps = {"phrases": {}, "acronyms": {}}
    maps[first_kind][first_term] = frozenset({Entity(EntityClass.DIAGNOSES, "a")})
    maps[second_kind][second_term] = maps[second_kind].get(second_term, frozenset()) | {
        Entity(second_class, "b")
    }
    with pytest.raises(InvalidInputError, match=re.escape(repr(second_term))) as error:
        Gazetteer(**maps)
    assert ", ".join(sorted(("diagnoses/a", f"{second_class}/b"))) in str(error.value)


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


@pytest.mark.parametrize("diagnosis", list(Diagnosis))
@pytest.mark.parametrize("defect", ["missing-field", "empty-list", "missing-diagnosis"])
def test_missing_variants(tmp_path: Path, diagnosis: Diagnosis, defect: str) -> None:
    """Každá diagnóza pětice vyžaduje neprázdné varianty."""
    data = json.loads(REPOSITORY_DIAGNOSIS_CANDIDATES.read_text(encoding="utf-8"))
    match defect:
        case "missing-field":
            del data["candidates"][diagnosis]["variants_en"]
        case "empty-list":
            data["candidates"][diagnosis]["variants_en"] = []
        case "missing-diagnosis":
            del data["candidates"][diagnosis]
    path = tmp_path / "candidates.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    cause = f"chybí variants_en: {diagnosis}"
    assert re.search(cause, str(path)) is None
    with pytest.raises(InvalidInputError, match=cause):
        load_gazetteer(REPOSITORY_EXTRACTION_TERMS, path)


def test_shared_entity_keeps_both_vocabularies(tmp_path: Path) -> None:
    """Stejný klíč ve slovníku a poolu zachová výrazy obou zdrojů."""
    data = json.loads(REPOSITORY_EXTRACTION_TERMS.read_text(encoding="utf-8"))
    data["diagnoses"]["diabetes"] = {
        "keywords_en": ["zzz sugar disease"],
        "acronyms_en": [],
    }
    path = tmp_path / "terms.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    gazetteer = load_gazetteer(path, REPOSITORY_DIAGNOSIS_CANDIDATES)
    for mention in ("zzz sugar disease", "T2DM"):
        assert gazetteer.entities_of(mention) == {
            Entity(EntityClass.DIAGNOSES, "diabetes")
        }


@pytest.mark.parametrize(("kind", "term"), [("phrases", "x"), ("acronyms", "ABC")])
def test_single_term_entities(kind: str, term: str) -> None:
    """Jednoznaková fráze i samotná zkratka zpřístupní svou entitu."""
    entity = Entity(EntityClass.DIAGNOSES, "a")
    maps = {"phrases": {}, "acronyms": {}}
    maps[kind][term] = frozenset({entity})
    gazetteer = Gazetteer(**maps)
    assert gazetteer.entities == {entity}
    assert gazetteer.entities_of(term) == {entity}


def test_unknown_term_is_refused_without_private_value(gazetteer: Gazetteer) -> None:
    """Odmítnutí neznámého výrazu neprozradí jeho text."""
    with pytest.raises(InvalidInputError) as error:
        gazetteer.term_of("synthetic private phrase")
    assert "synthetic private phrase" not in str(error.value)
