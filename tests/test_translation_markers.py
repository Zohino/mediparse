"""Testy maskování značek ___ číslovanými [[n]] a jejich obnovy."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import pytest

from tests.support import REPOSITORY, load_script

if TYPE_CHECKING:
    from types import ModuleType

SCRIPT: Final = REPOSITORY / "translation" / "markers.py"


@pytest.fixture
def markers(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Načte skript markers.

    Returns:
        Načtený modul.
    """
    return load_script(SCRIPT, monkeypatch)


def test_mask_numbers_across_note(markers: ModuleType) -> None:
    """Čísla značek běží napříč celou zprávou a další zpráva začíná od 1."""
    assert markers.mask("a ___ b ___\n\nc ___") == "a [[1]] b [[2]]\n\nc [[3]]"
    assert markers.mask("x ___") == "x [[1]]"


def test_mask_keeps_longer_and_shorter_runs(markers: ModuleType) -> None:
    """Řady čtyř a dvou podtržítek se nemaskují."""
    assert markers.mask("a ____ b __ c ___") == "a ____ b __ c [[1]]"


@pytest.mark.parametrize("text", ["plain", "", "a\n\nb"])
def test_mask_leaves_note_without_marker(markers: ModuleType, text: str) -> None:
    """Zpráva bez značek zůstane beze změny."""
    assert markers.mask(text) == text


def test_restore_tolerates_spaces_and_extra_numbers(markers: ModuleType) -> None:
    """Obnova zvládne mezery uvnitř značky i číslo navíc."""
    assert markers.restore("a [[ 3 ]] b [[1]] c [[ 17]]") == "a ___ b ___ c ___"


def test_problems_none_for_swapped_order(markers: ModuleType) -> None:
    """Přehozené pořadí čísel není problém."""
    problems = markers.placeholder_problems("[[2]] a [[1]]", 2)
    assert problems == markers.PlaceholderProblems((), (), ())


def test_missing_number_is_reported(markers: ModuleType) -> None:
    """Chybějící číslo se ohlásí."""
    problems = markers.placeholder_problems("[[1]] [[3]]", 3)
    assert problems.missing == (2,)
    assert problems.extra == ()
    assert problems.duplicated == ()


def test_problems_extra_includes_zero_and_beyond(markers: ModuleType) -> None:
    """Nula i číslo za počtem značek jsou navíc."""
    problems = markers.placeholder_problems("[[0]] [[1]] [[3]]", 1)
    assert problems.extra == (0, 3)
    assert problems.missing == ()


def test_number_used_twice_is_duplicated(markers: ModuleType) -> None:
    """Číslo použité dvakrát je zdvojené."""
    problems = markers.placeholder_problems("[[1]] [[1]] [[2]]", 2)
    assert problems.duplicated == (1,)
    assert problems.missing == ()


def test_problems_note_without_markers(markers: ModuleType) -> None:
    """Zpráva bez značek nemá žádný problém."""
    assert markers.placeholder_problems("text", 0) == markers.PlaceholderProblems(
        (), (), ()
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("a [[1]] [[ 2 ]]", 2),
        ("a [[1]] ___", 2),
        ("a ____ __", 0),
        ("[[1]][[2]]", 0),
        ("text", 0),
    ],
)
def test_restored_blanks(markers: ModuleType, text: str, expected: int) -> None:
    """Počet obnovených značek odpovídá ručnímu orákulu."""
    assert markers.restored_blanks(text) == expected
