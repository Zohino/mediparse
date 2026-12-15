"""Veřejné vstupy a pravidla reference pro testy."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mediparse.infrastructure.reference_rules_file import load_reference_rules
from tests.support import REPOSITORY

if TYPE_CHECKING:
    from mediparse.domain.extraction_reference import ReferenceRules

ICD = REPOSITORY / "resources/icd"
FIXTURES = REPOSITORY / "tests/fixtures/extraction_reference"


def reference_rules() -> ReferenceRules:
    """Složí pravidla z veřejných map v repu.

    Returns:
        Pravidla všech kandidátů.
    """
    return load_reference_rules(
        REPOSITORY / "config/extraction_terms.json",
        candidates=REPOSITORY / "config/diagnosis_candidates.json",
        icd=ICD,
    )
