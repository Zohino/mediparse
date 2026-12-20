"""Kontrakty kategorií a výběru entit extrakce."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest

from mediparse.domain.diagnosis import Diagnosis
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
    REPOSITORY_DIAGNOSIS_CANDIDATES,
    REPOSITORY_ENTITY_AGREEMENT,
    REPOSITORY_ENTITY_SELECTION,
    REPOSITORY_EXTRACTION_CATEGORIES,
    REPOSITORY_EXTRACTION_TERMS,
    REPOSITORY_POOL_AGREEMENT,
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
        "health_factors",
        "hospital_medications",
        "home_medications",
        "allergies",
    }
    assert scope.verified == {
        EntityClass.DIAGNOSES: "diagnoses",
        EntityClass.SYMPTOMS: "symptoms",
        EntityClass.PROCEDURES: "procedures",
        EntityClass.HEALTH_FACTORS: "health_factors",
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
        (lambda data: data.pop("pool"), "Field required"),
        (
            lambda data: data["pool"]["by_threshold"].append("diabetes"),
            "duplicitní diagnózy",
        ),
        (
            lambda data: data["pool"]["by_threshold"].append("pneumonia"),
            "duplicitní diagnózy",
        ),
        (
            lambda data: data["pool"]["by_threshold"].remove("copd"),
            "chybí diagnózy klasifikace: copd",
        ),
        (
            lambda data: data["pool"]["exceptions"].append("heart_failure"),
            "Input should be 'diabetes'",
        ),
        (lambda data: data["pool"].update(extra=True), "Extra inputs"),
        (lambda data: data["pool"]["by_threshold"].append(""), "at least 1"),
        (
            lambda data: data["pool"].update(exceptions=["pneumonia", "pneumonia"]),
            "duplicitní diagnózy",
        ),
        (
            lambda data: data["pool"].update(by_threshold=[]),
            "klasifikace: atrial_fibrillation, ckd, copd, diabetes",
        ),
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
        "missing-pool",
        "duplicate-pool",
        "pool-overlap",
        "pool-missing-classification",
        "pool-exception-outside-classification",
        "pool-extra",
        "pool-empty-key",
        "pool-duplicate-exception",
        "pool-missing-order",
    ],
)
def test_invalid_selection_rejected(
    tmp_path: Path, modify: Callable[[dict[str, Any]], object], message: str
) -> None:
    """Výběr vyžaduje úplné třídy, platný práh a jedinečné entity i úplný pool."""
    data: dict[str, Any] = {
        "pool": {
            "by_threshold": ["diabetes", "copd", "ckd", "atrial_fibrillation"],
            "exceptions": ["pneumonia"],
        },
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
        assert set(selection.entities[entity_class]) == _reaching_threshold(
            agreement[category], selection.measures[entity_class], selection.threshold
        )


def _reaching_threshold(
    rows: list[dict[str, Any]], measure: SelectionMeasure, threshold: float
) -> set[str]:
    denominator = (
        "tvrzeni" if measure is SelectionMeasure.CODE_GIVEN_ASSERTION else "icd"
    )
    return {
        row["klic"]
        for row in rows
        if row[denominator] and row["icd_tvrzeni"] / row[denominator] >= threshold
    }


def test_pool_matches_agreement_threshold() -> None:
    """Pool odpovídá měřené shodě a výjimky doplňují klasifikační pětici."""
    selection = load_entity_selection(REPOSITORY_ENTITY_SELECTION)
    agreement = json.loads(REPOSITORY_POOL_AGREEMENT.read_text(encoding="utf-8"))
    expected = _reaching_threshold(
        agreement, selection.measures[EntityClass.DIAGNOSES], selection.threshold
    )
    assert set(selection.pool.by_threshold) == expected
    assert set(selection.pool.exceptions) == set(Diagnosis) - expected


def test_selection_oracle() -> None:
    """Počty a hraniční entity odpovídají nezávislému ručnímu výpočtu."""
    selection = load_entity_selection(REPOSITORY_ENTITY_SELECTION)
    assert set(selection.pool.by_threshold) == {
        "diabetes",
        "heart_failure",
        "copd",
        "ckd",
        "atrial_fibrillation",
        "aki",
    }
    assert selection.pool.exceptions == (Diagnosis.PNEUMONIA,)
    entities = selection.entities
    assert {key: len(value) for key, value in entities.items()} == {
        "diagnoses": 52,
        "symptoms": 24,
        "procedures": 9,
        "health_factors": 4,
        "drugs": 195,
    }
    assert set(entities[EntityClass.HEALTH_FACTORS]) == {
        "smoking",
        "dnr",
        "homelessness",
        "long_term_insulin",
    }
    assert "661" in entities[EntityClass.DIAGNOSES]
    assert "105" in entities[EntityClass.DIAGNOSES]
    assert "141" not in entities[EntityClass.DIAGNOSES]
    assert "37" in entities[EntityClass.PROCEDURES]
    assert "47" not in entities[EntityClass.PROCEDURES]
    assert "ascorbic acid" in entities[EntityClass.DRUGS]
    assert "magnesium citrate" not in entities[EntityClass.DRUGS]
    terms = json.loads(REPOSITORY_EXTRACTION_TERMS.read_text(encoding="utf-8"))
    assert set(terms["symptoms"]) - set(entities[EntityClass.SYMPTOMS]) == {
        "R09",
        "R26",
        "R29",
        "R40",
    }
    assert "R32" in entities[EntityClass.SYMPTOMS]


def test_selected_entities_exist_in_terms() -> None:
    """Vybrané klíče mají výrazy ve slovníku třídy nebo v kandidátech poolu."""
    terms = json.loads(REPOSITORY_EXTRACTION_TERMS.read_text(encoding="utf-8"))
    selection = load_entity_selection(REPOSITORY_ENTITY_SELECTION)
    for entity_class, entities in selection.entities.items():
        assert set(entities) <= terms[entity_class].keys()
    candidates = json.loads(REPOSITORY_DIAGNOSIS_CANDIDATES.read_text(encoding="utf-8"))
    assert {*selection.pool.by_threshold, *selection.pool.exceptions} <= candidates[
        "candidates"
    ].keys()
