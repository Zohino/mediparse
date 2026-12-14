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
    ("category", "changes", "message"),
    [
        ("home_medications", {"reference": "prescriptions"}, "reference.*remainder"),
        ("symptoms", {"reference": "procedures_icd"}, "zdroj třídy"),
        ("home_medications", {"sections": "remainder"}, "právě jednu.*remainder"),
        (
            "symptoms",
            {"reference": None, "sections": ["allergies"]},
            "právě jednu.*remainder",
        ),
        ("procedures", None, "všechny třídy"),
        (
            "allergies",
            {"sections": ["allergies", "medications_on_admission"]},
            "opakuje",
        ),
        ("allergies", {"sections": ["allergies", "allergies"]}, "opakuje"),
        ("allergies", {"sections": ["nonexistent"]}, "mimo lexikon"),
        ("allergies", {"sections": []}, "at least 1"),
        ("", {}, "at least 1"),
        ("allergies", {"reference": "DELETE"}, "Field required"),
        ("allergies", {"entity_class": "unknown"}, "Input should be"),
        ("allergies", {"extra": True}, "Extra inputs"),
    ],
)
def test_invalid_categories_rejected(
    tmp_path: Path, category: str, changes: dict[str, Any] | None, message: str
) -> None:
    """Každé porušení kontraktu odmítne loader s odpovídající příčinou."""
    data = json.loads(REPOSITORY_EXTRACTION_CATEGORIES.read_text(encoding="utf-8"))
    if changes is None:
        del data["categories"][category]
    elif not category:
        data["categories"][category] = data["categories"].pop("allergies")
    else:
        data["categories"][category].update(changes)
        if changes.get("reference") == "DELETE":
            del data["categories"][category]["reference"]
    path = tmp_path / "categories.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(InvalidInputError, match=message):
        load_extraction_categories(path, REPOSITORY_LEXICON)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("threshold", 0, "greater than 0"),
        ("threshold", 1.5, "less than or equal to 1"),
        ("entities", {"diagnoses": "DELETE"}, "entities.*všechny třídy"),
        ("measures", {"diagnoses": "DELETE"}, "measures.*všechny třídy"),
        ("entities", {"diagnoses": []}, "at least 1"),
        ("entities", {"diagnoses": ["a", "a"]}, "duplicitní"),
        ("entities", {"diagnoses": [""]}, "at least 1"),
        ("extra", True, "Extra inputs"),
        ("measures", {"diagnoses": "unknown"}, "Input should be"),
    ],
)
def test_invalid_selection_rejected(
    tmp_path: Path,
    field: str,
    value: float | dict[str, str | list[str]],
    message: str,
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
    if isinstance(value, dict):
        data[field].update(value)
        if value.get("diagnoses") == "DELETE":
            del data[field]["diagnoses"]
    else:
        data[field] = value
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
