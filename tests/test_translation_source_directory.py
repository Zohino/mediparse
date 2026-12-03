"""Atomický zápis adresáře zdrojových textů překladu."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from mediparse.domain.inputs import InvalidInputError
from mediparse.infrastructure.translation_source import NoteTextDirectory

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


def test_interrupted_write_leaves_no_files(tmp_path: Path) -> None:
    """Přerušený proud nezanechá cíl ani dočasný adresář."""

    def notes() -> Iterator[tuple[str, str]]:
        yield "a", "x"
        raise RuntimeError

    with pytest.raises(RuntimeError):
        NoteTextDirectory(tmp_path / "en").write(notes())
    assert list(tmp_path.iterdir()) == []


def test_write_refuses_directory_with_other_files(tmp_path: Path) -> None:
    """Jiné soubory v cíli zůstanou beze změny a staging zmizí."""
    out = tmp_path / "en"
    out.mkdir()
    (out / "marker.json").write_text("{}", encoding="utf-8")
    with pytest.raises(InvalidInputError, match=r"^Výstupní adresář není prázdný\.$"):
        NoteTextDirectory(out).write([("a", "x")])
    assert sorted(p.name for p in tmp_path.iterdir()) == ["en"]
    assert [p.name for p in out.iterdir()] == ["marker.json"]
    assert (out / "marker.json").read_bytes() == b"{}"


@pytest.mark.parametrize(
    ("entry", "expected"),
    [(None, False), ("", False), ("marker.json", True), ("a.txt", True)],
    ids=["missing", "empty", "marker", "text"],
)
def test_has_entries_sees_any_file(
    tmp_path: Path, entry: str | None, *, expected: bool
) -> None:
    """Jakákoli položka znamená neprázdný cíl, neexistující cíl je volný."""
    out = tmp_path / "en"
    if entry is not None:
        out.mkdir()
        if entry:
            (out / entry).touch()
    assert NoteTextDirectory(out).has_entries() is expected


def test_write_stages_next_to_target(tmp_path: Path) -> None:
    """Rozpracovaný export leží ve skrytém sourozeneckém adresáři cíle."""
    staged_entries = []

    def notes() -> Iterator[tuple[str, str]]:
        yield "a", "x"
        staged_entries.extend(p.name for p in tmp_path.iterdir())
        yield "b", "y"

    NoteTextDirectory(tmp_path / "en").write(notes())
    assert len(staged_entries) == 1
    assert staged_entries[0].startswith(".en-")
    assert sorted(p.name for p in (tmp_path / "en").iterdir()) == ["a.txt", "b.txt"]
