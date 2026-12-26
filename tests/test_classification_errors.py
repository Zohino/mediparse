"""Ruční orákulum priorit zmínek a výsledků klasifikace."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

from mediparse.domain.classification_errors import DiagnosisMentions, outcome_of
from mediparse.domain.gazetteer_search import GazetteerSearch
from mediparse.domain.inputs import InvalidInputError
from mediparse.infrastructure.assertion_rules_file import load_assertion_rules
from tests.note_slots_support import TEXT
from tests.section_support import REPOSITORY_LEXICON
from tests.support import REPOSITORY_ASSERTION_RULES

if TYPE_CHECKING:
    from mediparse.domain.gazetteer import Gazetteer


def diagnosis_mentions(gazetteer: Gazetteer) -> DiagnosisMentions:
    """Složí pravidla z reálných configů.

    Returns:
        Pravidla pro konstruované texty.
    """
    return DiagnosisMentions(
        gazetteer=gazetteer,
        lexicon=REPOSITORY_LEXICON,
        assertion=load_assertion_rules(REPOSITORY_ASSERTION_RULES),
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            TEXT,
            {
                "diabetes": ("affirmed", "diabetes"),
                "pneumonia": ("negated", "pneumonia"),
                "atrial_fibrillation": ("uncertain", "atrial fibrillation"),
                "copd": ("affirmed", "COPD was treated"),
            },
        ),
        (
            "Family History:\nFather had diabetes.\n\nBrief Hospital Course:\nReturn if you develop pneumonia. No COPD.\n",
            {
                "diabetes": ("family_history", "diabetes"),
                "pneumonia": ("hypothetical", "pneumonia"),
                "copd": ("negated", "COPD"),
            },
        ),
        (
            "Return if you develop pneumonia. Possible Pneumonia.",
            {"pneumonia": ("uncertain", "Pneumonia.")},
        ),
        (
            "Family History:\nFather had pneumonia.\n\nBrief Hospital Course:\nReturn if you develop Pneumonia.",
            {"pneumonia": ("hypothetical", "Pneumonia.")},
        ),
        (
            "Brief Hospital Course:\nNo pneumonia.\n\nFamily History:\nFather had Pneumonia.",
            {"pneumonia": ("family_history", "Pneumonia.")},
        ),
        (
            "Patient has pneumonia. Pneumonia was treated.",
            {"pneumonia": ("affirmed", "pneumonia")},
        ),
    ],
)
def test_strongest_mention_matches_reading(
    gazetteer: Gazetteer,
    text: str,
    expected: dict[str, tuple[str, str]],
) -> None:
    """Stavy a pozice odpovídají přečtení textu, nikoli výpočtu klasifikátoru."""
    assert diagnosis_mentions(gazetteer).strongest(
        "synthetic-note", text, GazetteerSearch(gazetteer).mentions(text)
    ) == {
        key: (status, text.index(phrase)) for key, (status, phrase) in expected.items()
    }


@pytest.mark.parametrize(
    ("coded", "predicted", "expected"),
    [
        (True, True, "tp"),
        (False, True, "fp"),
        (True, False, "fn"),
        (False, False, "tn"),
    ],
)
def test_outcome(*, coded: bool, predicted: bool, expected: str) -> None:
    """Každá kombinace má očekávaný výsledek vůči ICD."""
    assert outcome_of(coded=coded, predicted=predicted) == expected


def test_unknown_family_section_refused(gazetteer: Gazetteer) -> None:
    """Neznámý rodinný oddíl zastaví sestavení pravidel."""
    rules = diagnosis_mentions(gazetteer)
    with pytest.raises(
        InvalidInputError, match="Rodinné oddíly jsou mimo lexikon: unknown"
    ):
        replace(
            rules,
            assertion=rules.assertion.model_copy(
                update={"family_sections": ("unknown",)}
            ),
        )
