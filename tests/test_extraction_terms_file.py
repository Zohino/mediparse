"""Odmítnutí vad sdíleného slovníku na hranici vstupu."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING

import pytest

from mediparse.domain.extraction_scope import EntityClass
from mediparse.domain.inputs import InvalidInputError
from mediparse.infrastructure.extraction_terms_file import load_extraction_terms
from tests.support import REPOSITORY_EXTRACTION_TERMS

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize("entity_class", list(EntityClass))
def test_unknown_entry_field(tmp_path: Path, entity_class: EntityClass) -> None:
    """Překlep pole se odmítne v každé třídě."""
    data = json.loads(REPOSITORY_EXTRACTION_TERMS.read_text(encoding="utf-8"))
    next(iter(data[entity_class].values()))["keyword_en"] = ["x"]
    path = tmp_path / "terms.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(InvalidInputError, match="keyword_en"):
        load_extraction_terms(path)


@pytest.mark.parametrize(
    ("defect", "cause"),
    [
        ("empty-keywords", "keywords_en"),
        ("empty-key", "String should have at least 1 character"),
        ("empty-class", "symptoms"),
        ("unknown-class", r"allergies\s+Extra inputs are not permitted"),
        ("overlap", "překrývají"),
    ],
)
def test_invalid_terms(tmp_path: Path, defect: str, cause: str) -> None:
    """Neúplný slovník a kolize předpon nejsou platnými vstupy."""
    data = json.loads(REPOSITORY_EXTRACTION_TERMS.read_text(encoding="utf-8"))
    match defect:
        case "empty-keywords":
            next(iter(data["diagnoses"].values()))["keywords_en"] = []
        case "empty-key":
            data["diagnoses"][""] = data["diagnoses"].pop("98")
        case "empty-class":
            data["symptoms"] = {}
        case "unknown-class":
            data["allergies"] = {}
        case "overlap":
            first, second = list(data["health_factors"].values())[:2]
            second["icd9_prefixes"] = first["icd9_prefixes"]
            second["icd10_prefixes"] = first["icd10_prefixes"]
    path = tmp_path / "terms.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    assert re.search(cause, str(path)) is None
    with pytest.raises(InvalidInputError, match=cause):
        load_extraction_terms(path)
