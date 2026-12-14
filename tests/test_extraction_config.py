"""Kontrakty kategorií a výběru entit extrakce."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest

from mediparse.domain.extraction_scope import (
    EntityClass,
    ExtractionCategories,
    ReferenceTable,
    SelectionMeasure,
)
from mediparse.domain.inputs import InvalidInputError
from mediparse.infrastructure.extraction_config import (
    load_entity_selection,
    load_extraction_categories,
)
from tests.section_support import REPOSITORY_LEXICON
from tests.support import (
    REPOSITORY_ENTITY_AGREEMENT,
    REPOSITORY_ENTITY_SELECTION,
    REPOSITORY_EXTRACTION_CATEGORIES,
    REPOSITORY_EXTRACTION_TERMS,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


def test_repository_categories_load() -> None:
    """Kategorie a jejich zdroje odpovídají definici S68a."""
    scope = load_extraction_categories(
        REPOSITORY_EXTRACTION_CATEGORIES, REPOSITORY_LEXICON
    )
    assert set(scope.categories) == {
        "diagnoses",
        "symptoms",
        "procedures",
        "hospital_medications",
        "home_medications",
        "allergies",
    }
    assert scope.verified == {
        EntityClass.DIAGNOSES: "diagnoses",
        EntityClass.SYMPTOMS: "symptoms",
        EntityClass.PROCEDURES: "procedures",
        EntityClass.DRUGS: "hospital_medications",
    }
    assert (
        scope.categories["hospital_medications"].reference
        is ReferenceTable.PRESCRIPTIONS
    )
    assert scope.categories["home_medications"].reference is None
    assert scope.categories["allergies"].reference is None


@pytest.mark.parametrize(
    ("modify", "message"),
    [
        (
            lambda data: data["categories"]["home_medications"].update(
                reference="prescriptions"
            ),
            "reference.*remainder",
        ),
        (
            lambda data: data["categories"]["symptoms"].update(
                reference="procedures_icd"
            ),
            "zdroj třídy",
        ),
        (
            lambda data: data["categories"]["home_medications"].update(
                sections="remainder"
            ),
            "právě jednu.*remainder",
        ),
        (
            lambda data: data["categories"]["symptoms"].update(
                reference=None, sections=["allergies"]
            ),
            "právě jednu.*remainder",
        ),
        (
            lambda data: data["categories"].pop("procedures"),
            "procedures musí mít právě jednu",
        ),
        (
            lambda data: data["categories"]["allergies"].update(
                sections=["allergies", "medications_on_admission"]
            ),
            "opakuje",
        ),
        (
            lambda data: data["categories"]["allergies"].update(
                sections=["allergies", "allergies"]
            ),
            "opakuje",
        ),
        (
            lambda data: data["categories"]["allergies"].update(
                sections=["nonexistent"]
            ),
            "mimo lexikon",
        ),
        (
            lambda data: data["categories"]["allergies"].update(sections=[]),
            "at least 1",
        ),
        (
            lambda data: data["categories"].update({
                "": data["categories"].pop("allergies")
            }),
            "at least 1",
        ),
        (
            lambda data: data["categories"]["allergies"].pop("reference"),
            "Field required",
        ),
        (
            lambda data: data["categories"]["allergies"].update(entity_class="unknown"),
            "Input should be 'diagnoses'",
        ),
        (
            lambda data: data["categories"]["allergies"].update(extra=True),
            "Extra inputs",
        ),
        (lambda data: data.update(extra=True), "Extra inputs"),
        (
            lambda data: data["categories"]["allergies"].update(label_cs=""),
            "at least 1",
        ),
    ],
    ids=[
        "reference-in-sections",
        "wrong-reference",
        "two-remainders",
        "no-remainder",
        "missing-class",
        "shared-section",
        "duplicate-section",
        "unknown-section",
        "empty-sections",
        "empty-key",
        "missing-reference",
        "unknown-class",
        "category-extra",
        "root-extra",
        "empty-label",
    ],
)
def test_invalid_categories_rejected(
    tmp_path: Path, modify: Callable[[dict[str, Any]], object], message: str
) -> None:
    """Každé porušení kontraktu odmítne loader s odpovídající příčinou."""
    data = json.loads(REPOSITORY_EXTRACTION_CATEGORIES.read_text(encoding="utf-8"))
    modify(data)
    path = tmp_path / "categories.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(InvalidInputError, match=message):
        load_extraction_categories(path, REPOSITORY_LEXICON)


@pytest.mark.parametrize(
    ("modify", "message"),
    [
        (lambda data: data.update(threshold=0), "greater than 0"),
        (lambda data: data.update(threshold=1.5), "less than or equal to 1"),
        (lambda data: data["entities"].pop("diagnoses"), "entities.*všechny třídy"),
        (lambda data: data["measures"].pop("diagnoses"), "measures.*všechny třídy"),
        (lambda data: data["entities"].update(diagnoses=[]), "at least 1"),
        (lambda data: data["entities"].update(diagnoses=["a", "a"]), "duplicitní"),
        (lambda data: data["entities"].update(diagnoses=[""]), "at least 1"),
        (lambda data: data.update(extra=True), "Extra inputs"),
        (
            lambda data: data["measures"].update(diagnoses="unknown"),
            "Input should be 'code_given_assertion'",
        ),
        (lambda data: data.update(threshold="0.5"), "valid number"),
    ],
    ids=[
        "zero-threshold",
        "high-threshold",
        "missing-entities-class",
        "missing-measures-class",
        "empty-entities",
        "duplicate-entity",
        "empty-entity",
        "root-extra",
        "unknown-measure",
        "string-threshold",
    ],
)
def test_invalid_selection_rejected(
    tmp_path: Path, modify: Callable[[dict[str, Any]], object], message: str
) -> None:
    """Výběr vyžaduje úplné třídy, platný práh a jedinečné entity."""
    data: dict[str, Any] = {
        "threshold": 0.5,
        "measures": dict.fromkeys(EntityClass, "code_given_assertion"),
        "entities": {entity_class: ["a"] for entity_class in EntityClass},
    }
    path = tmp_path / "selection.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    assert load_entity_selection(path).threshold == pytest.approx(0.5)
    modify(data)
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(InvalidInputError, match=message):
        load_entity_selection(path)


def test_categories_require_context() -> None:
    """Model bez lexikonu odmítne validaci i platného vstupu."""
    data = load_extraction_categories(
        REPOSITORY_EXTRACTION_CATEGORIES, REPOSITORY_LEXICON
    ).model_dump()
    with pytest.raises(TypeError, match="context"):
        ExtractionCategories.model_validate(data)


def test_selection_matches_agreement_threshold() -> None:
    """Explicitní výběr odpovídá měření ověřované kategorie při daném prahu."""
    selection = load_entity_selection(REPOSITORY_ENTITY_SELECTION)
    categories = load_extraction_categories(
        REPOSITORY_EXTRACTION_CATEGORIES, REPOSITORY_LEXICON
    )
    agreement = json.loads(REPOSITORY_ENTITY_AGREEMENT.read_text(encoding="utf-8"))
    for entity_class, category in categories.verified.items():
        denominator = (
            "tvrzeni"
            if selection.measures[entity_class] is SelectionMeasure.CODE_GIVEN_ASSERTION
            else "icd"
        )
        expected = {
            row["klic"]
            for row in agreement[category]
            if row[denominator]
            and row["icd_tvrzeni"] / row[denominator] >= selection.threshold
        }
        assert set(selection.entities[entity_class]) == expected


def test_selection_oracle() -> None:
    """Počty a hraniční entity odpovídají nezávislému ručnímu výpočtu."""
    entities = load_entity_selection(REPOSITORY_ENTITY_SELECTION).entities
    assert {key: len(value) for key, value in entities.items()} == {
        "diagnoses": 52,
        "symptoms": 24,
        "procedures": 9,
        "drugs": 188,
    }
    assert "105" in entities[EntityClass.DIAGNOSES]
    assert "141" not in entities[EntityClass.DIAGNOSES]
    assert "37" in entities[EntityClass.PROCEDURES]
    assert "47" not in entities[EntityClass.PROCEDURES]
    assert "ascorbic acid" not in entities[EntityClass.DRUGS]
    terms = json.loads(REPOSITORY_EXTRACTION_TERMS.read_text(encoding="utf-8"))
    assert set(terms["symptoms"]) - set(entities[EntityClass.SYMPTOMS]) == {
        "R09",
        "R26",
        "R29",
        "R40",
    }
    assert "R32" in entities[EntityClass.SYMPTOMS]


def test_selected_entities_exist_in_terms() -> None:
    """Vybrané klíče mají výrazy ve slovníku dané třídy."""
    terms = json.loads(REPOSITORY_EXTRACTION_TERMS.read_text(encoding="utf-8"))
    selection = load_entity_selection(REPOSITORY_ENTITY_SELECTION)
    for entity_class, entities in selection.entities.items():
        assert set(entities) <= terms[entity_class].keys()


def test_duplicate_category_key_rejected(tmp_path: Path) -> None:
    """Loader odmítne opakovaný klíč kategorie v surovém JSON."""
    text = REPOSITORY_EXTRACTION_CATEGORIES.read_text(encoding="utf-8")
    category = json.dumps(json.loads(text)["categories"]["allergies"])
    text = text.replace('"allergies": {', f'"allergies": {category}, "allergies": {{')
    path = tmp_path / "categories.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(InvalidInputError, match=r"duplicitní klíč.*allergies"):
        load_extraction_categories(path, REPOSITORY_LEXICON)


def test_duplicate_measure_key_rejected(tmp_path: Path) -> None:
    """Loader odmítne opakovanou třídu v měřítkách surového JSON."""
    text = REPOSITORY_ENTITY_SELECTION.read_text(encoding="utf-8")
    text = text.replace(
        '"diagnoses": "code_given_assertion"',
        '"diagnoses": "assertion_given_code", "diagnoses": "code_given_assertion"',
    )
    path = tmp_path / "selection.json"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(InvalidInputError, match=r"duplicitní klíč.*diagnoses"):
        load_entity_selection(path)
