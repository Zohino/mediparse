"""Rezerva překladu nad maskovaným textem a průběžné číslování značek."""

# Skript běží samostatně; kontrakt dělení tvoří jeho soukromé funkce.

from __future__ import annotations

import functools
import hashlib
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
from hypothesis import assume, given

from mediparse.domain.note_text import deid_markers
from mediparse.domain.section_headers import section_texts
from tests.note_tokens_support import (
    SECTION_NOTE,
    SECTION_PARTS,
    copy_prepare,
    marker_tokenizer,
    notes,
    word_tokenizer,
)
from tests.section_support import REPOSITORY_LEXICON
from tests.support import REPOSITORY, REPOSITORY_SECTION_HEADERS, load_script
from tests.workdir_support import read_plan_lines, write_cohort

if TYPE_CHECKING:
    from collections.abc import Sequence
    from types import ModuleType


KEY_HEADER = {
    "window": 2048,
    "model": "m",
    "revision": "r",
    "dtype": "bfloat16",
    "max_model_len": 2048,
    "masking": "[[n]]",
    "decoding": {"temperature": 0.0, "stop_token_ids": [1, 106]},
}
KEY_TOKEN_IDS = [2, 5, 7]


def _stub_generation_config(
    prepare: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    stop_tokens: int | list[int] = 2,
) -> None:
    """Nahradí načítání konfigurace generování bez přístupu k Hubu."""
    monkeypatch.setattr(
        prepare.GenerationConfig,
        "from_pretrained",
        lambda *_a, **_k: SimpleNamespace(eos_token_id=stop_tokens),
    )


@pytest.fixture
def prepare(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Načte kopii přípravy s malým oknem bez přístupu k Hubu.

    Returns:
        Skript s oknem 25 tokenů a rezervou 1,0.
    """
    return _small_prepare(tmp_path, monkeypatch)


def _small_prepare(root: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    directory = root / "translation"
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


# Zdrojové texty, pořadí ID a volby CLI jsou nezávislé vstupy přípravy.
def _run_main(  # ruff: ignore[too-many-arguments]
    prepare: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    texts: Sequence[str],
    *,
    arguments: tuple[str, ...] = (),
    ids: Sequence[str] | None = None,
) -> int:
    source = tmp_path / "en.parquet"
    write_cohort(
        source,
        dict(
            zip(
                ids or [f"n{number}" for number in range(1, len(texts) + 1)],
                texts,
                strict=True,
            )
        ),
    )
    monkeypatch.setattr(
        prepare.AutoTokenizer, "from_pretrained", lambda *_a, **_k: marker_tokenizer()
    )
    _stub_generation_config(prepare, monkeypatch)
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
            *arguments,
        ],
    )
    return prepare.main()


@pytest.mark.parametrize(
    "case",
    [
        ("a ___ ___\n\nb ___ ___", None, 0, "Rozděleno 1 zpráv na 2 částí z 1 zpráv."),
        (" ".join(["a"] * 30), None, 0, "Rozděleno 1 zpráv na 3 částí z 1 zpráv."),
        ("a", "{}", 1, "Neplatný lexikon sekcí"),
    ],
    ids=["split", "long-line", "invalid-lexicon"],
)
def test_prepare_logs_counts_without_note_ids(
    prepare: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    case: tuple[str, str | None, int, str],
) -> None:
    """Log dělení i neplatného lexikonu zachová příčinu bez tracebacku a ID zprávy."""
    text, lexicon_content, code, message = case
    lexicon = REPOSITORY_SECTION_HEADERS
    if lexicon_content is not None:
        lexicon = tmp_path / "invalid.json"
        lexicon.write_text(lexicon_content, encoding="utf-8")
    assert (
        _run_main(
            prepare,
            tmp_path,
            monkeypatch,
            [text],
            arguments=("--lexicon", str(lexicon)),
        )
        == code
    )
    assert "n1" not in caplog.text
    assert any(log.startswith(message) for log in caplog.messages)
    assert "Traceback" not in caplog.text
    if lexicon_content is not None:
        assert "neodpovídá schématu" in caplog.text


def test_prompts_use_masked_split_with_original_digest(
    prepare: ModuleType, tmp_path: Path
) -> None:
    """Požadavky nesou dvě maskované části a společný otisk původních bajtů."""
    path = tmp_path / "n1.txt"
    raw = b"a ___ ___\n\nb ___ ___"
    path.write_bytes(raw)
    tokenizer = marker_tokenizer()
    expected_parts = ["a [[1]] [[2]]", "b [[3]] [[4]]"]

    prompts = prepare.note_prompts(
        tokenizer,
        REPOSITORY_LEXICON,
        prepare.SourceNote(path.stem, path.read_bytes().decode("utf-8"), {}),
    )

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


@pytest.mark.parametrize("beyond", [False, True])
def test_requests_record_splitting_without_changing_header(
    prepare: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    beyond: bool,
) -> None:
    """Provenance dělení je mimo hlavičku určující klíče požadavků."""
    assert (
        _run_main(
            prepare,
            tmp_path,
            monkeypatch,
            [SECTION_NOTE],
            arguments=("--output-beyond-window",) if beyond else (),
        )
        == 0
    )
    plan = json.loads(
        (tmp_path / "work/requests.jsonl")
        .read_text(encoding="utf-8")
        .partition("\n")[0]
    )
    assert plan["splitting"] == {
        "lexicon_sha256": hashlib.sha256(
            REPOSITORY_SECTION_HEADERS.read_bytes()
        ).hexdigest(),
        "split_ratio": 1.0,
    }
    assert set(plan) - {"splitting"} == set(KEY_HEADER)

    assert plan["window"] == 25
    assert plan["max_model_len"] == (50 if beyond else 25)


def test_output_beyond_window_len_is_window_plus_reserve(
    prepare: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rezerva je zaokrouhlená nahoru a přidaná k oknu vstupu."""
    assert prepare.OUTPUT_BEYOND_WINDOW_LEN == 50
    assert (
        load_script(
            REPOSITORY / "translation/prepare.py", monkeypatch
        ).OUTPUT_BEYOND_WINDOW_LEN
        == 6554
    )


@pytest.mark.parametrize(
    ("words", "limit", "expected"),
    [(7, 25, True), (13, 25, False), (13, 50, True), (22, 50, True), (23, 50, False)],
)
def test_fits_with_output_beyond_window(
    prepare: ModuleType, words: int, limit: int, *, expected: bool
) -> None:
    """Prompt má tři tokeny režie a zdroj jeden token na slovo."""
    assert prepare.fits(word_tokenizer(), " ".join(["a"] * words), limit) is expected


@pytest.mark.parametrize(("limit", "expected"), [(15, 1), (25, 0)])
def test_mid_section_parts_are_counted_in_requests(
    prepare: ModuleType,
    tmp_path: Path,
    limit: int,
    expected: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Zkonstruovaná zpráva přesekne při menším okně jen první sekci."""
    path = tmp_path / "note.txt"
    path.write_text(
        "Chief Complaint:\na b c\na b c\nHistory of Present Illness:\nx",
        encoding="utf-8",
    )
    # Sekce mají 8 a 5 slov, prompty 11 a 8. Při limitu 15 se vejde 6 slov:
    # části „Chief Complaint:\na b c“ (5), „a b c“ (3), druhá sekce (5).
    # Při limitu 25 se vejde 11 slov: části jsou celé sekce (8 a 5).
    _stub_generation_config(prepare, monkeypatch)
    prompts = prepare.note_prompts(
        word_tokenizer(),
        REPOSITORY_LEXICON,
        prepare.SourceNote(path.stem, path.read_bytes().decode("utf-8"), {}),
        limit,
    )
    assert (
        sum(
            prepare._request_line(prepare._key_header(limit), prompt)["mid_section"]
            for prompt in prompts
        )
        == expected
    )


def test_key_is_sha256_of_canonical_json(prepare: ModuleType) -> None:
    """Kanonický JSON odpovídá nezávislému orákulu spočítanému sha256sum."""
    assert (
        prepare._key(KEY_HEADER, KEY_TOKEN_IDS)
        == "e5390a2bf6f0b49191fb4de3a0f0e7747c7bb932fddc52e0869d8d45c75c21b7"
    )


@pytest.mark.parametrize(
    ("change", "token_ids"),
    [
        ({"model": "m2"}, KEY_TOKEN_IDS),
        ({"revision": "r2"}, KEY_TOKEN_IDS),
        ({"dtype": "float16"}, KEY_TOKEN_IDS),
        ({"window": 4096}, KEY_TOKEN_IDS),
        ({"max_model_len": 4096}, KEY_TOKEN_IDS),
        ({"masking": "<<n>>"}, KEY_TOKEN_IDS),
        ({"decoding": {"temperature": 0.7, "stop_token_ids": [1, 106]}}, KEY_TOKEN_IDS),
        ({"decoding": {"temperature": 0.0, "stop_token_ids": [1]}}, KEY_TOKEN_IDS),
        ({}, [2, 5, 8]),
    ],
    ids=[
        "model",
        "revision",
        "dtype",
        "window",
        "max_model_len",
        "masking",
        "temperature",
        "stop_token_ids",
        "prompt_token_ids",
    ],
)
def test_key_changes_with_each_component(
    prepare: ModuleType, change: dict[str, object], token_ids: list[int]
) -> None:
    """Změna jediné složky vynutí nový překlad."""
    assert prepare._key({**KEY_HEADER, **change}, token_ids) != prepare._key(
        KEY_HEADER, KEY_TOKEN_IDS
    )


def test_requests_key_follows_revision_and_stop_tokens(
    prepare: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Revize i stop tokeny konfigurace generování se promítnou do klíče."""
    path = tmp_path / "note.txt"
    path.write_text("a", encoding="utf-8")
    prompts = prepare.note_prompts(
        word_tokenizer(),
        REPOSITORY_LEXICON,
        prepare.SourceNote(path.stem, path.read_bytes().decode("utf-8"), {}),
        25,
    )

    def key(stop_tokens: int | list[int]) -> str:
        """Vrátí klíč požadavku pro zadané stop tokeny.

        Returns:
            Otisk požadavku s aktuální revizí modelu.
        """
        _stub_generation_config(prepare, monkeypatch, stop_tokens)
        return prepare._request_line(prepare._key_header(25), prompts[0])["key"]

    baseline = key(2)
    assert key(2) == baseline
    assert key([2, 3]) != baseline
    monkeypatch.setattr(prepare, "REVISION", "other")
    assert key(2) != baseline


def test_keys_differ_only_by_max_model_len(
    prepare: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stejný prompt má při jiném rozpočtu výstupu jiný klíč."""
    path = tmp_path / "note.txt"
    path.write_text("a", encoding="utf-8")
    _stub_generation_config(prepare, monkeypatch)
    plans = [
        prepare._request_line(
            prepare._key_header(limit),
            prepare.note_prompts(
                word_tokenizer(),
                REPOSITORY_LEXICON,
                prepare.SourceNote(path.stem, path.read_bytes().decode("utf-8"), {}),
                limit,
            )[0],
        )
        for limit in (25, 50)
    ]
    assert plans[0]["prompt_token_ids"] == plans[1]["prompt_token_ids"]
    assert plans[0]["key"] != plans[1]["key"]


def test_prompts_record_marker_count_per_part(
    prepare: ModuleType, tmp_path: Path
) -> None:
    """Každá část nese vlastní počet značek vstupu."""
    path = tmp_path / "n1.txt"
    path.write_text("a b c ___\n\nb ___ ___", encoding="utf-8")
    prompts = prepare.note_prompts(
        marker_tokenizer(),
        REPOSITORY_LEXICON,
        prepare.SourceNote(path.stem, path.read_bytes().decode("utf-8"), {}),
    )
    assert [prompt.markers for prompt in prompts] == [1, 2]


def test_main_writes_part_facts_in_request_lines(
    prepare: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Počty značek a obsahu kryje přímo plán."""
    assert _run_main(prepare, tmp_path, monkeypatch, ["a b c ___\n\nb ___ ___"]) == 0
    workdir = tmp_path / "work"
    requests = [
        json.loads(line)
        for line in (workdir / "requests.jsonl").read_text(encoding="utf-8").split("\n")
        if line
    ][1:]
    assert [
        (request["id"], request["markers"], request["content_chars"])
        for request in requests
    ] == [
        ("n1/1", 1, 8),
        ("n1/2", 2, 11),
    ]
    assert {path.name for path in workdir.iterdir()} == {"requests.jsonl"}


def test_plan_is_header_line_then_one_request_per_note_part(
    prepare: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Dvě zprávy dají hlavičku a tři části v pořadí zdroje."""
    assert (
        _run_main(prepare, tmp_path, monkeypatch, ["a ___ ___\n\nb ___ ___", "a"]) == 0
    )
    lines = (tmp_path / "work/requests.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 4
    header, *requests = map(json.loads, lines)
    assert set(header) == {*KEY_HEADER, "splitting"}
    assert set(header["splitting"]) == {"lexicon_sha256", "split_ratio"}
    assert [request["id"] for request in requests] == ["n1/1", "n1/2", "n2"]
    assert all(
        {"markers", "content_chars", "mid_section"} <= request.keys()
        for request in requests
    )
    assert not (tmp_path / "work/parts.json").exists()
    assert not (tmp_path / "work/requests.jsonl.tmp").exists()

    assert "Rozděleno 1 zpráv na 2 částí z 2 zpráv." in caplog.messages


def test_keys_unchanged_by_line_format(
    prepare: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Klíč vychází z kanonické hlavičky bez provenance dělení."""
    assert _run_main(prepare, tmp_path, monkeypatch, ["a ___ ___\n\nb ___ ___"]) == 0
    header, *requests = [
        json.loads(line)
        for line in (tmp_path / "work/requests.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    header.pop("splitting")
    for request in requests:
        canonical = json.dumps(
            {**header, "prompt_token_ids": request["prompt_token_ids"]},
            sort_keys=True,
            separators=(",", ":"),
        )
        assert request["key"] == hashlib.sha256(canonical.encode()).hexdigest()


def test_interrupted_prepare_leaves_no_plan(
    prepare: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Výjimka na druhé zprávě odstraní rozpracovaný plán."""
    original = prepare.note_prompts

    def fail(
        tokenizer: object, lexicon: object, note: SimpleNamespace, limit: int
    ) -> object:
        if note.note_id == "n2":
            message = "přerušení"
            raise RuntimeError(message)
        return original(tokenizer, lexicon, note, limit)

    monkeypatch.setattr(prepare, "note_prompts", fail)
    with pytest.raises(RuntimeError, match="přerušení"):
        _run_main(prepare, tmp_path, monkeypatch, ["a", "a"])
    assert not (tmp_path / "work/requests.jsonl").exists()
    assert not (tmp_path / "work/requests.jsonl.tmp").exists()


@given(notes())
def test_part_marker_counts_sum_to_source_markers(text: str) -> None:
    """Skutečné dělení zachová součet značek podle nezávislé definice."""
    with (
        pytest.MonkeyPatch.context() as monkeypatch,
        tempfile.TemporaryDirectory() as directory,
    ):
        prepare = _small_prepare(Path(directory), monkeypatch)
        parts = prepare.parts(marker_tokenizer(), REPOSITORY_LEXICON, text)
        assume(len(parts) > 1)
        assert sum(prepare.restored_blanks(part) for part in parts) == deid_markers(
            text
        )


def test_prompts_record_content_chars_per_part(
    prepare: ModuleType, tmp_path: Path
) -> None:
    """Maskovaná značka přispěje pěti znaky do ručního součtu patnáct."""
    path = tmp_path / "n1.txt"
    path.write_text("Name: ___\nAge: 5", encoding="utf-8")
    prompts = prepare.note_prompts(
        word_tokenizer(),
        REPOSITORY_LEXICON,
        prepare.SourceNote(path.stem, path.read_bytes().decode("utf-8"), {}),
    )
    assert [prompt.content_chars for prompt in prompts] == [15]


@given(notes())
def test_part_content_chars_sum_to_masked_content(text: str) -> None:
    """Součet obsahu skutečných promptů odpovídá nezávislému regexu."""
    with (
        pytest.MonkeyPatch.context() as monkeypatch,
        tempfile.TemporaryDirectory() as directory,
    ):
        root = Path(directory)
        prepare = _small_prepare(root, monkeypatch)
        path = root / "n1.txt"
        path.write_text(text, encoding="utf-8")
        prompts = prepare.note_prompts(
            marker_tokenizer(),
            REPOSITORY_LEXICON,
            prepare.SourceNote(path.stem, path.read_bytes().decode("utf-8"), {}),
        )
        assume(len(prompts) > 1)
        assert sum(prompt.content_chars for prompt in prompts) == len(
            re.sub(r"\s", "", prepare.mask(text))
        )


def test_main_reads_cohort_table(
    prepare: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Plán zachová pořadí a otisky textů kohorty."""
    texts = ["a", "b"]
    assert _run_main(prepare, tmp_path, monkeypatch, texts) == 0
    rows = read_plan_lines(tmp_path / "work")[1:]
    assert [row["note_id"] for row in rows] == ["n1", "n2"]
    assert [row["source_sha256"] for row in rows] == [
        hashlib.sha256(text.encode("utf-8")).hexdigest() for text in texts
    ]


def test_unsorted_source_leaves_no_plan(
    prepare: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Neplatné pořadí odstraní rozpracovaný plán."""
    assert _run_main(prepare, tmp_path, monkeypatch, ["a", "b"], ids=["n2", "n1"]) == 1
    assert not (tmp_path / "work/requests.jsonl").exists()
    assert not (tmp_path / "work/requests.jsonl.tmp").exists()


def test_empty_source_leaves_no_plan(
    prepare: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Prázdný zdroj odmítne přípravu bez plánu i dočasného souboru."""
    assert _run_main(prepare, tmp_path, monkeypatch, []) == 1
    assert f"V {tmp_path / 'en.parquet'} nejsou žádné zprávy." in caplog.messages
    assert not (tmp_path / "work/requests.jsonl").exists()
    assert not (tmp_path / "work/requests.jsonl.tmp").exists()
