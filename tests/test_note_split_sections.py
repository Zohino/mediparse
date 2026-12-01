"""Začátky skutečných částí a přeseknutí sekcí nad zkonstruovaným textem."""

from itertools import accumulate, pairwise
from typing import Final

import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

from mediparse.domain.note_tokens import mid_section_parts, part_starts
from mediparse.domain.section_headers import section_texts
from tests.section_support import REPOSITORY_LEXICON
from tests.support import REPOSITORY, load_script


@pytest.mark.parametrize(
    ("text", "parts", "expected"),
    [
        (
            "Chief Complaint:\nchest pain\n\nHistory of Present Illness:\nline one\n\nline two\n\nPhysical Exam:\nnormal",
            [
                "Chief Complaint:\nchest pain\n\nHistory of Present Illness:\nline one",
                "line two",
                "Physical Exam:\nnormal",
            ],
            (False, True, False),
        ),
        (
            "Allergies:\nnone\n\n  Physical Exam:\nnormal",
            ["Allergies:\nnone", "Physical Exam:\nnormal"],
            (False, False),
        ),
        (
            "Physical Exam:\nfirst\n\nPhysical Exam:\nsecond",
            ["Physical Exam:\nfirst", "Physical Exam:\nsecond"],
            (False, True),
        ),
        (
            "Brief Hospital Course:\n\nbody",
            ["Brief Hospital Course:", "body"],
            (False, True),
        ),
        ("a\n\nb", ["a", "b"], (False, True)),
    ],
    ids=[
        "inside-section",
        "indented-header",
        "repeated-header",
        "orphaned-header",
        "other",
    ],
)
def test_mid_section_parts(
    text: str, parts: list[str], expected: tuple[bool, ...]
) -> None:
    """Ruční orákula rozlišují skutečnou hranici od textu uvnitř sekce."""
    assert mid_section_parts(text, parts, REPOSITORY_LEXICON) == expected


def test_repeated_line_is_found_after_previous_part() -> None:
    """Stejný řádek v další části má offset 37, nikoli offset prvního výskytu."""
    text = "Medications on Admission:\n- aspirin\n\n- aspirin\nmore"
    parts = ["Medications on Admission:\n- aspirin", "- aspirin\nmore"]
    assert part_starts(text, parts) == (0, 37)


def test_part_not_in_text_is_refused() -> None:
    """Část s chybějícím řádkem není úsekem zprávy."""
    with pytest.raises(ValueError, match="Část není úsekem zprávy"):
        part_starts("a", ["b"])


_HEADERS: Final = tuple(
    f"{name}:"
    for section in REPOSITORY_LEXICON.sections.values()
    for name in section.synonyms
)


@st.composite
def _notes(draw: st.DrawFn) -> str:
    """Sestaví řádky a hlavičky s různým počtem prázdných řádků.

    Returns:
        Neprázdný text vhodný pro skutečné dělení.
    """
    lines = draw(
        st.lists(
            st.one_of(
                st.from_regex(r"[a-z ]{1,20}", fullmatch=True),
                st.sampled_from(_HEADERS),
                st.sampled_from(REPOSITORY_LEXICON.preamble).map(
                    lambda name: f"{name}: ___"
                ),
            ),
            min_size=1,
            max_size=20,
        )
    )
    indents = draw(
        st.lists(st.sampled_from(("", "  ")), min_size=len(lines), max_size=len(lines))
    )
    separator = draw(st.sampled_from(("\n", "\n\n", "\n\n\n")))
    return separator.join(
        indent + line for indent, line in zip(indents, lines, strict=True)
    )


def _split(text: str, limit: int) -> list[str]:
    with pytest.MonkeyPatch.context() as monkeypatch:
        script = load_script(REPOSITORY / "translation/note_parts.py", monkeypatch)
        try:
            parts = script.split(
                section_texts(text, REPOSITORY_LEXICON),
                lambda value: len(value) <= limit,
            )
        except script.UnsplittableError:
            assume(False)  # ruff: ignore[boolean-positional-value-in-call]
    return parts


@given(_notes(), st.integers(20, 200))
def test_starts_locate_real_split(text: str, limit: int) -> None:
    """Skutečné dělení zachová pořadí začátků a první část nezačíná uprostřed."""
    assume(text.strip())
    parts = _split(text, limit)
    starts = part_starts(text, parts)
    assert all(len(part) <= limit for part in parts)
    assert "".join("".join(parts).split()) == "".join(text.split())
    chunks = section_texts(text, REPOSITORY_LEXICON)
    offsets = tuple(accumulate(map(len, chunks), initial=0))
    for start, mid in zip(
        starts, mid_section_parts(text, parts, REPOSITORY_LEXICON), strict=True
    ):
        if mid:
            chunk = next(
                chunk
                for offset, chunk in zip(offsets, chunks, strict=False)
                if offset <= start < offset + len(chunk)
            )
            assert len(chunk.strip()) > limit
    assert all(a < b for a, b in pairwise(starts))
    for start, part in zip(starts, parts, strict=True):
        first = next(line.strip() for line in part.split("\n") if line.strip())
        assert text[start:].startswith(first)
    assert mid_section_parts(text, parts, REPOSITORY_LEXICON)[0] is False


@pytest.mark.parametrize("text", [" ", "\n", " \r\n ", " \n "])
def test_whitespace_part_starts_at_cursor(text: str) -> None:
    """Zpráva z bílých znaků má jednu část bez přeseknutí sekce."""
    assert part_starts(text, [text]) == (0,)
    assert mid_section_parts(text, [text], REPOSITORY_LEXICON) == (False,)
