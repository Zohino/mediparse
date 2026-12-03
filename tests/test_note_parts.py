"""Testy dělení zprávy na části a skládání částí zpátky."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import pytest

from mediparse.domain.note_tokens import mid_section_parts
from mediparse.domain.section_headers import section_texts
from tests.section_support import REPOSITORY_LEXICON
from tests.support import REPOSITORY, load_script

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType

SCRIPT: Final = REPOSITORY / "translation" / "note_parts.py"
TWO_BLOCKS: Final = 8
SHORT_LINES: Final = 5
NEWLINE_SECTIONS_NOTE: Final = "Chief Complaint:\nchest pain\nHistory of Present Illness:\nline one\nline two\nPast Medical History:\nHTN\n"


def _within(limit: int) -> Callable[[str], bool]:
    return lambda part: len(part) <= limit


@pytest.fixture
def parts(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Načte skript note_parts.

    Returns:
        Načtený modul.
    """
    return load_script(SCRIPT, monkeypatch)


@pytest.mark.parametrize(
    ("sections", "text"),
    [
        (("  Hlavička\n\n\nobsah  \n",), "  Hlavička\n\n\nobsah  \n"),
        (
            section_texts(NEWLINE_SECTIONS_NOTE, REPOSITORY_LEXICON),
            NEWLINE_SECTIONS_NOTE,
        ),
        (section_texts("  \n", REPOSITORY_LEXICON), "  \n"),
        ((), ""),
    ],
)
def test_text_that_fits_is_returned_unchanged(
    parts: ModuleType, sections: tuple[str, ...], text: str
) -> None:
    """Text, který se vejde, se vrátí beze změny, aby ID tokenů zůstala stejná."""
    assert parts.split(sections, _within(len(text))) == [text]


def test_long_text_is_split_on_block_boundaries(parts: ModuleType) -> None:
    """Dlouhý text se dělí na hranicích bloků a každá část splní predikát."""
    text = "a" * 5 + "\n\n" + "b" * 5 + "\n\n" + "c" * 5

    result = parts.split((text,), _within(TWO_BLOCKS))

    assert result == ["aaaaa", "bbbbb", "ccccc"]


def test_blocks_are_packed_greedily(parts: ModuleType) -> None:
    """Bloky se balí do jedné části, dokud se vejdou."""
    text = "aaa\n\nbbb\n\nccc"

    result = parts.split((text,), _within(TWO_BLOCKS))

    assert result == ["aaa\n\nbbb", "ccc"]


def test_block_that_does_not_fit_is_split_by_lines(parts: ModuleType) -> None:
    """Blok, který se nevejde sám, se dělí po řádcích."""
    text = "head\n\nl1\nl2\nl3\nl4\n\ntail"

    result = parts.split((text,), _within(SHORT_LINES))

    assert result == ["head", "l1\nl2", "l3\nl4", "tail"]


@pytest.mark.parametrize(
    ("text", "limit", "expected"),
    [
        ("aaa bbb ccc", 7, ["aaa bbb", "ccc"]),
        ("aa  bb\tcc", 6, ["aa  bb", "cc"]),
        ("a bc    d", 5, ["a bc", "d"]),
    ],
)
def test_line_that_does_not_fit_is_split_on_whitespace(
    parts: ModuleType, text: str, limit: int, expected: list[str]
) -> None:
    """Dělení na slova zachová původní mezery uvnitř částí."""
    assert parts.split((text,), _within(limit)) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("abcdefghij", ["abcd", "efgh", "ij"]),
        ("xy abcdefghij z", ["xy", "abcd", "efgh", "ij", "z"]),
    ],
)
def test_word_that_does_not_fit_is_split_by_characters(
    parts: ModuleType, text: str, expected: list[str]
) -> None:
    """Přerostlé slovo se rozdělí po znacích bez spojení ocasu."""
    assert parts.split((text,), _within(4)) == expected


def test_split_line_does_not_merge_with_neighbours(parts: ModuleType) -> None:
    """Ocas rozděleného řádku zůstane samostatný."""
    assert parts.split(("short\naaa bbb ccc\nend",), _within(7)) == [
        "short",
        "aaa bbb",
        "ccc",
        "end",
    ]


def test_character_that_does_not_fit_raises(parts: ModuleType) -> None:
    """Okno bez místa na jediný znak je neplatné."""
    with pytest.raises(ValueError, match=r"^Znak se nevejde do okna\.$"):
        parts.split(("ab",), _within(0))


def test_word_split_parts_start_mid_section(parts: ModuleType) -> None:
    """Části rozděleného řádku začínají uvnitř sekce kromě první."""
    text = "Chief Complaint:\naaa bbb ccc\n"
    result = parts.split(section_texts(text, REPOSITORY_LEXICON), _within(7))
    assert result == ["Chief", "Complai", "nt:", "aaa bbb", "ccc"]
    assert mid_section_parts(text, result, REPOSITORY_LEXICON) == (
        False,
        True,
        True,
        True,
        True,
    )


def test_join_restores_text_up_to_normalization(parts: ModuleType) -> None:
    """Spojené části dají původní text s jedním prázdným řádkem mezi bloky."""
    text = "aaa\n\n\n\nbbb\n\nccc"

    result = parts.join(parts.split((text,), _within(TWO_BLOCKS)))

    assert result == "aaa\n\nbbb\n\nccc"


def test_part_ids_of_single_part_is_note_id(parts: ModuleType) -> None:
    """Jediná část nese ID zprávy."""
    assert parts.part_ids("n", 1) == ["n"]


def test_part_ids_number_parts_from_one(parts: ModuleType) -> None:
    """Více částí se číslují od jedné za lomítkem."""
    assert parts.part_ids("n", 3) == ["n/1", "n/2", "n/3"]


@pytest.mark.parametrize(
    ("limit", "expected"),
    [
        (
            60,
            [
                "Chief Complaint:\nchest pain",
                "History of Present Illness:\nline one\nline two",
                "Past Medical History:\nHTN",
            ],
        ),
        *[
            (
                limit,
                [
                    "Chief Complaint:\nchest pain",
                    "History of Present Illness:\nline one\nline two\nPast Medical History:\nHTN",
                ],
            )
            for limit in (71, 72)
        ],
    ],
)
def test_sections_are_packed_whole(
    parts: ModuleType, limit: int, expected: list[str]
) -> None:
    """Sekce se balí celé s původním oddělovačem uvnitř části."""
    result = parts.split(
        section_texts(NEWLINE_SECTIONS_NOTE, REPOSITORY_LEXICON), _within(limit)
    )
    assert result == expected
    assert mid_section_parts(NEWLINE_SECTIONS_NOTE, result, REPOSITORY_LEXICON) == (
        False,
    ) * len(expected)


def test_oversized_section_falls_back_to_lines(parts: ModuleType) -> None:
    """Přerostlá sekce se rozdělí po řádcích a její ocas zůstane samostatný."""
    result = parts.split(
        section_texts(NEWLINE_SECTIONS_NOTE, REPOSITORY_LEXICON), _within(40)
    )
    assert result == [
        "Chief Complaint:\nchest pain",
        "History of Present Illness:\nline one",
        "line two",
        "Past Medical History:\nHTN",
    ]
    assert mid_section_parts(NEWLINE_SECTIONS_NOTE, result, REPOSITORY_LEXICON) == (
        False,
        False,
        True,
        False,
    )


def test_whitespace_section_is_not_a_part(parts: ModuleType) -> None:
    """Bílá sekce nevytvoří prázdný požadavek."""
    assert parts.split(
        section_texts("\n\nChief Complaint:\nx\n", REPOSITORY_LEXICON), _within(17)
    ) == ["Chief Complaint:", "x"]


def test_section_budget_uses_trimmed_text(parts: ModuleType) -> None:
    """Okrajové bílé znaky sekce nespotřebují rozpočet společné části."""
    assert parts.split(("x" * 6, "   aaaa\n", "b"), _within(7)) == ["xxxxxx", "aaaa\nb"]


def test_content_chars_counts_non_whitespace(parts: ModuleType) -> None:
    """Ruční součet obsahu zahrnuje maskovanou značku a vynechá mezery."""
    assert parts.content_chars("Name: [[1]]\nAge: 5") == 15
