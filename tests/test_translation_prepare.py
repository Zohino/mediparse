"""Rezerva překladu nad maskovaným textem a průběžné číslování značek."""

# Skript běží samostatně; kontrakt dělení tvoří jeho soukromé funkce.

from __future__ import annotations

import functools
import hashlib
import json
import shutil
import sys
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

from mediparse.domain.section_headers import section_texts
from tests.note_tokens_support import (
    SECTION_NOTE,
    SECTION_PARTS,
    copy_prepare,
    marker_tokenizer,
    word_tokenizer,
)
from tests.section_support import REPOSITORY_LEXICON
from tests.support import REPOSITORY, REPOSITORY_SECTION_HEADERS, load_script

if TYPE_CHECKING:
    from pathlib import Path
    from types import ModuleType


@pytest.fixture
def prepare(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Načte kopii přípravy s malým oknem bez přístupu k Hubu.

    Returns:
        Skript s oknem 25 tokenů a rezervou 1,0.
    """
    directory = tmp_path / "translation"
    shutil.copytree(
        REPOSITORY / "translation",
        directory,
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    path = copy_prepare(directory, window=25, split_ratio=1.0)
    return load_script(path, monkeypatch)


def test_budget_counts_prompt_and_masked_source(prepare: ModuleType) -> None:
    """Sedm tokenů maskovaného bloku a tři tokeny chatu dávají prompt deset."""
    assert prepare.budget(marker_tokenizer(), "a [[1]] [[2]]") == (10, 7)


def test_parts_reserve_room_after_masking(prepare: ModuleType) -> None:
    """Maskování vynutí dvě části s rezervou a číslováním přes hranici bloků."""
    tokenizer = marker_tokenizer()
    text = "a ___ ___\n\nb ___ ___"
    # Zkonstruovaná zpráva: originál má 6 tokenů, maskovaná 2 + 4*3 = 14.
    # Režie chatu je 3: v okně 25 zbude originálu 16 >= 6, masce 8 < 14.
    # Každý maskovaný blok má 7 tokenů a zbude mu 25 - (7 + 3) = 15 >= 7.
    assert prepare.fits(tokenizer, text)
    assert not prepare.note_fits(tokenizer, text)

    parts = prepare.parts(tokenizer, REPOSITORY_LEXICON, text)

    assert parts == ["a [[1]] [[2]]", "b [[3]] [[4]]"]
    assert all(prepare.fits(tokenizer, part) for part in parts)


@pytest.mark.parametrize(
    "case",
    [
        ("a ___ ___\n\nb ___ ___", 0, "Rozděleno 1 zpráv na 2 částí z 1 zpráv."),
        (" ".join(["a"] * 30), 1, "Nejde rozdělit 1 zpráv."),
        ("a", 1, "Neplatný lexikon sekcí."),
    ],
    ids=["split", "unsplittable", "invalid-lexicon"],
)
def test_prepare_logs_counts_without_note_ids(
    prepare: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    case: tuple[str, int, str],
) -> None:
    """Log dělené i nedělitelné syntetické zprávy obsahuje jen počty."""
    text, code, message = case
    source = tmp_path / "en"
    source.mkdir()
    (source / "private-note.txt").write_text(text, encoding="utf-8")
    monkeypatch.setattr(
        prepare.AutoTokenizer, "from_pretrained", lambda *_a, **_k: marker_tokenizer()
    )
    monkeypatch.setattr(
        prepare.GenerationConfig,
        "from_pretrained",
        lambda *_a, **_k: SimpleNamespace(eos_token_id=2),
    )
    lexicon = REPOSITORY_SECTION_HEADERS
    if message == "Neplatný lexikon sekcí.":
        lexicon = tmp_path / "invalid.json"
        lexicon.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare",
            "--source",
            str(source),
            "--workdir",
            str(tmp_path / "work"),
            "--lexicon",
            str(lexicon),
        ],
    )
    assert prepare.main() == code
    assert "private-note" not in caplog.text
    assert message in caplog.messages
    assert "Traceback" not in caplog.text


def test_prompts_use_masked_split_with_original_digest(
    prepare: ModuleType, tmp_path: Path
) -> None:
    """Požadavky nesou dvě maskované části a společný otisk původních bajtů."""
    path = tmp_path / "n1.txt"
    raw = b"a ___ ___\n\nb ___ ___"
    path.write_bytes(raw)
    tokenizer = marker_tokenizer()
    expected_parts = ["a [[1]] [[2]]", "b [[3]] [[4]]"]

    prompts = prepare.note_prompts(tokenizer, REPOSITORY_LEXICON, path)

    assert [prompt.request_id for prompt in prompts] == ["n1/1", "n1/2"]
    assert [prompt.source_sha256 for prompt in prompts] == [
        hashlib.sha256(raw).hexdigest()
    ] * 2
    assert [prompt.token_ids for prompt in prompts] == [
        prepare.prompt_ids(tokenizer, part) for part in expected_parts
    ]


@pytest.mark.parametrize("text", ["a b c", "a b c\n\na b c\n\na b c\n\na b c"])
def test_parts_without_markers_keep_original_split(
    prepare: ModuleType, text: str
) -> None:
    """Bez značek je maskování identita a původní dělení se zachová."""
    tokenizer = marker_tokenizer()
    expected = prepare.split(
        section_texts(text, REPOSITORY_LEXICON),
        functools.partial(prepare.fits, tokenizer),
    )

    assert prepare.parts(tokenizer, REPOSITORY_LEXICON, text) == expected


def test_fits_includes_exact_budget_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Zbytek 11 minus prompt 7 se rovná čtyřem tokenům zdroje."""
    directory = tmp_path / "translation"
    shutil.copytree(
        REPOSITORY / "translation",
        directory,
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    script = load_script(
        copy_prepare(directory, window=11, split_ratio=1.0), monkeypatch
    )
    assert script.WINDOW == 11
    assert script.fits(word_tokenizer(), "a b c a") is True


def test_parts_prefer_section_boundary(prepare: ModuleType) -> None:
    """Maskování celé zprávy zachová číslování přes hranici sekce."""
    assert prepare.parts(word_tokenizer(), REPOSITORY_LEXICON, SECTION_NOTE) == list(
        SECTION_PARTS
    )


def test_requests_record_splitting_without_changing_header(
    prepare: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Provenance dělení je mimo hlavičku určující klíče požadavků."""
    monkeypatch.setattr(
        prepare.GenerationConfig,
        "from_pretrained",
        lambda *_a, **_k: SimpleNamespace(eos_token_id=2),
    )
    source = tmp_path / "en"
    source.mkdir()
    (source / "synthetic.txt").write_text(SECTION_NOTE, encoding="utf-8")
    monkeypatch.setattr(
        prepare.AutoTokenizer, "from_pretrained", lambda *_a, **_k: word_tokenizer()
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare",
            "--source",
            str(source),
            "--workdir",
            str(tmp_path / "work"),
            "--lexicon",
            str(REPOSITORY_SECTION_HEADERS),
        ],
    )
    assert prepare.main() == 0
    plan = json.loads((tmp_path / "work/requests.json").read_text(encoding="utf-8"))
    assert plan["splitting"] == {
        "lexicon_sha256": hashlib.sha256(
            REPOSITORY_SECTION_HEADERS.read_bytes()
        ).hexdigest(),
        "split_ratio": 1.0,
    }
    assert set(plan) - {"requests", "splitting"} == {
        "model",
        "revision",
        "dtype",
        "window",
        "masking",
        "decoding",
    }
