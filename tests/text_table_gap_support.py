"""Konstruovaná kohorta a ruční orákulum nesouladu S80."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import pytest

from mediparse.domain.extraction_reference import ReferenceManifest
from mediparse.domain.extraction_scope import EntityClass
from mediparse.domain.text_table_gap import GapScope
from mediparse.infrastructure.extraction_config import load_extraction_categories
from mediparse.infrastructure.gazetteer_file import load_gazetteer
from mediparse.infrastructure.section_lexicon_config import load_section_lexicon
from tests.note_slots_support import EXPECTED, TEXT
from tests.support import (
    REPOSITORY_DIAGNOSIS_CANDIDATES,
    REPOSITORY_EXTRACTION_CATEGORIES,
    REPOSITORY_EXTRACTION_TERMS,
    REPOSITORY_SECTION_HEADERS,
)

if TYPE_CHECKING:
    from mediparse.domain.extraction_scope import ExtractionCategories
    from mediparse.domain.note_slots import SlotManifest
    from mediparse.domain.text_table_gap import GapSummary

NOTES: Final = [
    ("synthetic-note-a", TEXT),
    ("synthetic-note-b", "No pneumonia."),
    ("synthetic-note-c", "Possible COPD."),
    ("synthetic-note-d", "COPD."),
]
SLOTS: Final = [("synthetic-note-a", *row) for row in EXPECTED] + [
    ("synthetic-note-c", "diagnoses", "diagnoses", "copd", "uncertain", True),
    ("synthetic-note-d", "diagnoses", "diagnoses", "copd", "affirmed", True),
]
REFERENCE: Final = [
    ("synthetic-note-a", "drugs", "aspirin"),
    ("synthetic-note-a", "drugs", "heparin"),
    ("synthetic-note-a", "diagnoses", "diabetes"),
    ("synthetic-note-a", "procedures", "216"),
    ("synthetic-note-b", "diagnoses", "pneumonia"),
    ("synthetic-note-c", "diagnoses", "copd"),
    ("synthetic-note-d", "drugs", "aspirin"),
]


def repository_categories() -> ExtractionCategories:
    """Načte kategorie s kontextem lexikonu repa.

    Returns:
        Validované kategorie.
    """
    return load_extraction_categories(
        REPOSITORY_EXTRACTION_CATEGORIES,
        load_section_lexicon(REPOSITORY_SECTION_HEADERS),
    )


def reference_manifest(slots: SlotManifest, digest: str) -> ReferenceManifest:
    """Sestaví referenci s nulami u všech kandidátů a skutečnou provenancí.

    Returns:
        Manifest čtyř konstruovaných zpráv.
    """
    counts = {}
    for entity in load_gazetteer(
        REPOSITORY_EXTRACTION_TERMS, REPOSITORY_DIAGNOSIS_CANDIDATES
    ).entities:
        counts.setdefault(entity.entity_class, {})[entity.key] = sum(
            cls == entity.entity_class and key == entity.key
            for _, cls, key in REFERENCE
        )
    return ReferenceManifest(
        reference_sha256=digest,
        cohort_sha256=slots.cohort_sha256,
        terms_sha256=slots.configs_sha256["terms"],
        candidates_sha256=slots.configs_sha256["candidates"],
        icd_sha256={},
        sources={},
        environment=slots.environment,
        notes=4,
        counts=counts,
        invalid_codes={},
    )


def assert_summary(summary: dict[GapScope, GapSummary]) -> None:
    """Porovná oba rozsahy se zlomky ručního orákula briefu."""
    candidates = {
        "diagnoses": (6, 3, 2, 4 / 6, 1 / 3),
        "hospital_medications": (2, 3, 1, 1 / 2, 2 / 3),
        "home_medications": (2, None, 1, 1 / 2, None),
        "allergies": (1, None, 1, 0, None),
        "procedures": (1, 1, 1, 0, 0),
        "symptoms": (0, 0, 0, None, None),
        "health_factors": (0, 0, 0, None, None),
    }
    selected = candidates | {
        "diagnoses": (5, 3, 2, 3 / 5, 1 / 3),
        "hospital_medications": (1, 3, 1, 0, 2 / 3),
    }
    for scope, rows, drugs in (
        ("candidates", candidates, (3, 3, 2, 1 / 3, 1 / 3)),
        ("selected", selected, (2, 3, 2, 0, 1 / 3)),
    ):
        actual = summary[GapScope(scope)]
        assert set(actual.categories) == rows.keys()
        for name, expected in rows.items():
            assert tuple(
                actual.categories[name].model_dump().values()
            ) == pytest.approx(expected)
        assert set(actual.whole_note) == {
            "diagnoses",
            "symptoms",
            "procedures",
            "health_factors",
            "drugs",
        }
        assert tuple(
            actual.whole_note[EntityClass.DRUGS].model_dump().values()
        ) == pytest.approx(drugs)
        for cls in ("diagnoses", "symptoms", "procedures", "health_factors"):
            assert actual.whole_note[EntityClass(cls)] == actual.categories[cls]
