"""Ruční orákula extrakce pohlaví a výpočtu shody."""

from collections import Counter

import pytest

from mediparse.domain.note_sex import sex_agreement, sex_in_note
from mediparse.domain.sex import Sex
from tests.section_support import REPOSITORY_LEXICON


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "Date of Birth:  ___             Sex:   F\n \nService: MEDICINE\n",
            Sex.FEMALE,
        ),
        ("Date of Birth: ___ Sex: M\nAllergies:\nnone\n", Sex.MALE),
        ("Sex: M  Service: MEDICINE\n", Sex.MALE),
        ("Name: ___ Sex: F\nSocial History:\nSex: M\n", Sex.FEMALE),
        ("Name: ___ Sex: F\nHistory:\nSex: M\n", Sex.FEMALE),
        ("Name: ___ Sex: F\nHistory:\nSex: M partners\n", Sex.FEMALE),
        ("Sex: ___\nAllergies:\nnone\n", None),
        ("Sex: M partners\nAllergies:\nnone\n", None),
        ("Sex:\nService: MEDICINE\n", None),
        ("Service: MEDICINE\nAllergies:\nnone\nSex: M\n", None),
    ],
)
def test_sex_in_note(text: str, expected: Sex | None) -> None:
    """Pole preambule má přesnou hodnotu a přednost prvního výskytu."""
    assert sex_in_note(text, REPOSITORY_LEXICON) is expected


def test_agreement() -> None:
    """Šest shod z deseti a sedm ženských referencí dávají podíly 0,6 a 0,7."""
    result = sex_agreement(
        Counter({
            (Sex.FEMALE, Sex.FEMALE): 4,
            (Sex.FEMALE, Sex.MALE): 2,
            (Sex.FEMALE, None): 1,
            (Sex.MALE, Sex.FEMALE): 1,
            (Sex.MALE, Sex.MALE): 2,
        })
    )
    assert result.model_dump(mode="json") == {
        "notes": 10,
        "counts": {
            "female": {"female": 4, "male": 2, "missing": 1},
            "male": {"female": 1, "male": 2, "missing": 0},
        },
        "accuracy": 0.6,
        "majority_share": 0.7,
    }
