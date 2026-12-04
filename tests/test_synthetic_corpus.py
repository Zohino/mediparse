"""Adaptér CorpusDirectory: texty po jazycích, odmítnutí neznámého jazyka a stabilní otisk."""

from __future__ import annotations

import re
from hashlib import sha256
from typing import TYPE_CHECKING

import pytest

from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.language import Language
from mediparse.synthetic.infrastructure.synthetic_corpus import CorpusDirectory
from tests.support import write_czech

if TYPE_CHECKING:
    from pathlib import Path


def _write(root: Path, relative: str, content: bytes) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def test_czech_notes_come_from_parquet(tmp_path: Path) -> None:
    """Angličtina pochází z txt, čeština ze schématu kohorty."""
    _write(tmp_path, "en/1-DS-1.txt", b"one")
    write_czech(tmp_path, {"1-DS-1": "jedna"})
    corpus = CorpusDirectory(tmp_path)

    assert corpus.notes(Language.CS) == {"1-DS-1": "jedna"}
    assert corpus.notes(Language.EN) == {"1-DS-1": "one"}


def test_missing_czech_parquet_is_empty(tmp_path: Path) -> None:
    """Korpus bez překladu je platný."""
    _write(tmp_path, "en/1-DS-1.txt", b"one")

    assert CorpusDirectory(tmp_path).notes(Language.CS) == {}


@pytest.mark.parametrize("language", list(Language))
def test_czech_directory_is_rejected(tmp_path: Path, language: Language) -> None:
    """Zapomenuté české txt se odmítnou."""
    _write(tmp_path, "en/1-DS-1.txt", b"one")
    _write(tmp_path, "cs/1-DS-1.txt", b"jedna")

    with pytest.raises(InvalidInputError, match=r"cs/1-DS-1\.txt"):
        CorpusDirectory(tmp_path).notes(language)


def test_missing_root_has_no_notes(tmp_path: Path) -> None:
    """Neexistující kořen je prázdný korpus."""
    corpus = CorpusDirectory(tmp_path / "missing")

    assert corpus.notes(Language.EN) == {}
    assert corpus.fingerprint() is None


def test_unknown_language_directory_is_refused(tmp_path: Path) -> None:
    """Adresář jazyka, který Language nezná, by byl v otisku, ale mimo audit."""
    _write(tmp_path, "en/90000001-DS-1.txt", b"english")
    _write(tmp_path, "de/90000001-DS-1.txt", b"deutsch")
    corpus = CorpusDirectory(tmp_path)

    with pytest.raises(InvalidInputError, match="nepovolené cesty: de") as raised:
        corpus.notes(Language.EN)
    assert "Adresář neznámého jazyka:" not in str(raised.value)
    with pytest.raises(InvalidInputError, match="nepovolené cesty: de"):
        corpus.fingerprint()


@pytest.mark.parametrize(
    ("relative", "directory"),
    [
        ("en/extra.csv", False),
        ("en/sub/x.txt", False),
        ("notes.parquet", False),
        ("extra", True),
        ("audit.json", True),
        ("en", False),
        ("en/note.txt", True),
    ],
)
def test_unexpected_corpus_path_is_refused(
    tmp_path: Path, relative: str, *, directory: bool
) -> None:
    """Otisk i čtení odmítnou cizí cestu v celém korpusu a uvedou ji v hlášce."""
    if directory:
        (tmp_path / relative).mkdir(parents=True)
    else:
        _write(tmp_path, relative, b"unexpected")
    corpus = CorpusDirectory(tmp_path)
    match = rf"cesty: (.*, )?{re.escape(relative)}[,.]"

    with pytest.raises(InvalidInputError, match=match):
        corpus.fingerprint()
    with pytest.raises(InvalidInputError, match=match):
        corpus.notes(Language.EN)


def test_expected_corpus_layout_is_accepted(tmp_path: Path) -> None:
    """Čtyři soubory metadat, anglické txt a český parquet odpovídají povolenému tvaru."""
    for name in ("audit.json", "provenance.json", "plans.jsonl", "labels.csv"):
        _write(tmp_path, name, b"metadata")
    _write(tmp_path, "en/note.txt", b"english")
    write_czech(tmp_path, {"1-DS-1": "cesky"})
    corpus = CorpusDirectory(tmp_path)

    assert corpus.fingerprint() is not None
    assert corpus.notes(Language.EN) == {"note": "english"}
    assert corpus.notes(Language.CS) == {"1-DS-1": "cesky"}


def test_fingerprint_covers_czech_parquet(tmp_path: Path) -> None:
    """Otisk odpovídá ručnímu výpisu sha256sum českého parquetu a anglického txt."""
    write_czech(tmp_path, {"1-DS-1": "jedna"})
    cs_bytes = (tmp_path / "cs.parquet").read_bytes()
    listing = f"{sha256(cs_bytes).hexdigest()}  cs.parquet\n"
    _write(tmp_path, "en/1-DS-1.txt", b"one")
    listing += f"{sha256(b'one').hexdigest()}  en/1-DS-1.txt\n"

    assert (
        CorpusDirectory(tmp_path).fingerprint() == sha256(listing.encode()).hexdigest()
    )


def test_fingerprint_of_czech_only_corpus_is_not_none(tmp_path: Path) -> None:
    """Samotný český soubor také vyžaduje audit."""
    write_czech(tmp_path, {"1-DS-1": "jedna"})
    listing = (
        f"{sha256((tmp_path / 'cs.parquet').read_bytes()).hexdigest()}  cs.parquet\n"
    )

    assert (
        CorpusDirectory(tmp_path).fingerprint() == sha256(listing.encode()).hexdigest()
    )


def test_fingerprint_changes_with_czech_parquet(tmp_path: Path) -> None:
    """Změna překladu zneplatní otisk."""
    write_czech(tmp_path, {"1-DS-1": "jedna"})
    before = CorpusDirectory(tmp_path).fingerprint()
    write_czech(tmp_path, {"1-DS-1": "dva"})

    assert CorpusDirectory(tmp_path).fingerprint() != before


def test_note_that_is_not_utf8_is_invalid_input(tmp_path: Path) -> None:
    """Zpráva mimo UTF-8 skončí InvalidInputError s cestou zprávy v korpusu."""
    _write(tmp_path, "en/90000001-DS-1.txt", b"\xff\xfe")

    with pytest.raises(InvalidInputError, match=r"en/90000001-DS-1\.txt"):
        CorpusDirectory(tmp_path).notes(Language.EN)


def test_note_path_is_language_directory_and_note_id(tmp_path: Path) -> None:
    """Cesta zprávy je ``<kořen>/en/<note_id>.txt``; disk se nečte."""
    root = tmp_path / "neexistuje"

    path = CorpusDirectory(root).note_path("9000-DS-1")

    assert path == root / "en" / "9000-DS-1.txt"


def test_text_written_to_note_path_is_read_back_by_notes(tmp_path: Path) -> None:
    """Skládání cesty a čtení zpráv stojí na stejném formátu souboru."""
    corpus = CorpusDirectory(tmp_path)
    path = corpus.note_path("9000-DS-1")
    path.parent.mkdir(parents=True)
    path.write_text("text", encoding="utf-8")

    assert corpus.notes(Language.EN) == {"9000-DS-1": "text"}
