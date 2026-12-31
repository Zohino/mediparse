"""Ruční orákula tokenizace, stráž, invalidace, publikace a kontrakt pro R."""

from __future__ import annotations

import json
import re
import shutil
import sys
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from typing import Literal
from unittest.mock import Mock, call, patch

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from mediparse.application.note_tokens import MeasureNoteTokens
from mediparse.domain.data_access import DataAccessError
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.note_tokens import NoteSplit, NoteTokens, TokenizerInfo
from mediparse.entrypoints import eda_note_tokens
from mediparse.entrypoints.eda_note_tokens import NoteTokensPaths
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.infrastructure import (
    hf_tokenizers,
    note_tokenization,
    note_tokens_sample,
    note_tokens_table,
)
from mediparse.infrastructure.eda_cache import is_current
from mediparse.infrastructure.eda_duckdb import EdaDatabase
from mediparse.infrastructure.hf_tokenizers import (
    HfTokenLengths,
    prompt_overhead,
    special_tokens,
)
from mediparse.infrastructure.note_texts_parquet import ParquetNoteTexts
from mediparse.infrastructure.note_tokens_sample import SampleNoteTexts
from mediparse.infrastructure.note_tokens_table import (
    ARTIFACT_NAMES,
    ParquetNoteTokens,
    artifacts,
    tokens_key,
)
from mediparse.infrastructure.parallel_texts import read_parallel
from mediparse.infrastructure.stage_config import load_stage_config
from mediparse.infrastructure.translation_script import ScriptSplitter, load_translation
from tests.note_tokens_support import (
    MASKED_SECTION_NOTE,
    NOTES,
    SECTION_NOTE,
    SECTION_PARTS,
    FakeSplitter,
    copy_prepare,
    marker_tokenizer,
    whitespace_tokenizer,
    word_tokenizer,
)
from tests.section_support import REPOSITORY_LEXICON
from tests.support import REPOSITORY, REPOSITORY_SECTION_HEADERS, load_script
from tests.workdir_support import write_cohort

TOKENIZER_KEYS = ("mmbert", "xlmr", "mdeberta", "translategemma")


@pytest.fixture
def inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> NoteTokensPaths:
    """Připraví syntetické tabulky a nahradí stahování lokálním tokenizérem.

    Returns:
        Vstupní cesty včetně lexikonu a výstupní adresář nástroje.
    """
    parquet = tmp_path / "tables"
    parquet.mkdir()
    (parquet / "synthetic.json").write_text('{"prefix":"t","rows":4}', encoding="utf-8")
    for name in ("discharge", "radiology"):
        pq.write_table(
            pa.table({
                "note_id": [row[0] for row in NOTES],
                "text": [row[1] for row in NOTES],
            }),
            parquet / f"{name}.parquet",
        )
    translation = tmp_path / "translation"
    shutil.copytree(
        REPOSITORY / "translation",
        translation,
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    english, czech = (
        tmp_path / "resources/synthetic/en",
        tmp_path / "resources/synthetic/cs.parquet",
    )
    english.mkdir(parents=True)
    (english / "a.txt").write_bytes(b"a b\r\n")
    write_cohort(czech, {"a": "a b č\r\n"}, language="cs")
    monkeypatch.setattr(
        note_tokenization, "load_tokenizer", lambda *_: word_tokenizer()
    )
    monkeypatch.setattr(note_tokenization, "ScriptSplitter", lambda *_: FakeSplitter())
    monkeypatch.setattr(note_tokenization, "load_position_limit", lambda *_: 512)
    lexicon = tmp_path / "config/section_headers.json"
    lexicon.parent.mkdir()
    shutil.copyfile(REPOSITORY_SECTION_HEADERS, lexicon)
    stage = lexicon.parent / "stage_transformers.json"
    shutil.copyfile(REPOSITORY / "config/stage_transformers.json", stage)
    return NoteTokensPaths(
        stage=stage,
        lexicon=lexicon,
        parquet=parquet,
        translation=translation,
        english=english,
        czech=czech,
        out=tmp_path / "cache",
    )


def test_manual_wordlevel_lengths_and_prompt() -> None:
    """Tři slova plus BOS/EOS mají pět tokenů; prompt přidá BOS, x a y."""
    tokenizer = word_tokenizer()
    texts = ["a b c", "", "  a b \n"]
    assert HfTokenLengths(tokenizer, special=True).lengths(texts) == [5, 2, 4]
    assert HfTokenLengths(tokenizer, special=False).lengths(texts) == [3, 0, 2]
    assert HfTokenLengths(tokenizer, special=False, strip=True).lengths(texts) == [
        3,
        0,
        2,
    ]
    assert HfTokenLengths(tokenizer, special=False).lengths([]) == []
    assert (
        special_tokens(tokenizer),
        prompt_overhead(
            load_translation(REPOSITORY / "translation").prompt_ids(
                tokenizer, "The weather is nice today."
            ),
            5,
        ),
    ) == (2, 3)


def test_cache_and_fresh_result_match_manual_oracle(inputs: NoteTokensPaths) -> None:
    """Cache zachová bajty a mtime; čerstvý běh má stejné řádky a ruční délky."""
    out = inputs.out
    assert eda_note_tokens.run(paths=inputs, environ={"CLAUDECODE": "1"}) is True
    directory = out / "tokens"
    before = {
        p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in directory.iterdir()
    }
    assert eda_note_tokens.run(paths=inputs, environ={"CLAUDECODE": "1"}) is False
    assert before == {
        p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in directory.iterdir()
    }
    fresh = out.parent / "fresh"
    assert eda_note_tokens.run(paths=replace(inputs, out=fresh), environ={}) is True
    for name, schema in artifacts(TOKENIZER_KEYS):
        actual = pq.read_table(directory / name)
        assert actual.schema.equals(schema)
        assert all(not field.nullable for field in actual.schema)
        assert actual.equals(pq.read_table(fresh / "tokens" / name))
        assert actual.equals(
            pq.read_table(REPOSITORY / "tests/fixtures/contracts" / name)
        )
    for name in ("discharge", "radiology"):
        actual = pq.read_table(directory / f"note_tokens_{name}.parquet").to_pydict()
        assert actual == {
            "note_id": ["n1", "n2", "n3", "n4"],
            "mmbert": [5, 2, 4, 5],
            "xlmr": [5, 2, 4, 5],
            "mdeberta": [5, 2, 4, 5],
            "translategemma": [3, 0, 2, 3],
        }
    assert pq.read_table(directory / "tokenizers.parquet")[
        "model_length"
    ].to_pylist() == [512, 512, 512, 2048]
    assert pq.read_table(directory / "translation_prompt.parquet").to_pylist() == [
        {"prompt_overhead": 3, "split_ratio": 2.2, "sample_limit": 1000}
    ]
    sample = pq.read_table(directory / "translation_sample.parquet").to_pylist()
    assert {(r["note_id"], r["fits"], r["parts"]) for r in sample} == {
        ("n1", False, 2),
        ("n3", True, 1),
        ("n4", False, 3),
    }
    parts = pq.read_table(directory / "translation_parts.parquet").to_pylist()
    assert {
        (
            r["note_table"],
            r["note_id"],
            r["part"],
            r["prompt_tokens"],
            r["source_tokens"],
            r["mid_section"],
        )
        for r in parts
    } == {
        (table, *row)
        for table in ("discharge", "radiology")
        for row in (
            ("n1", 1, 5, 2, False),
            ("n1", 2, 4, 1, True),
            ("n3", 1, 5, 2, False),
            ("n4", 1, 4, 1, False),
            ("n4", 2, 4, 1, True),
            ("n4", 3, 4, 1, True),
        )
    }
    assert pq.read_table(directory / "parallel_tokens.parquet").to_pydict() == {
        "pair_id": ["a"] * 4,
        "tokenizer": ["mmbert", "xlmr", "mdeberta", "translategemma"],
        "english": [2, 2, 2, 2],
        "czech": [3, 3, 3, 3],
    }


@pytest.mark.parametrize(
    "changed",
    [
        "radiology",
        "lexicon",
        "script",
        "shell",
        "pair",
        "czech_pair",
        "revision",
        "transformers",
        "tokenizers",
    ],
)
def test_each_scientific_input_invalidates_cache(
    inputs: NoteTokensPaths, changed: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Klíč zachytí tabulky, skripty překladu, páry, lexikon, model i knihovny."""
    eda_note_tokens.run(paths=inputs, environ={})
    old = (inputs.out / "tokens/cache.json").read_bytes()
    if changed == "radiology":
        path = inputs.parquet / "radiology.parquet"
        pq.write_table(
            pq.read_table(path).replace_schema_metadata({b"changed": b"1"}), path
        )
    elif changed == "lexicon":
        inputs.lexicon.write_bytes(inputs.lexicon.read_bytes() + b"\n")
    elif changed == "script":
        path = inputs.translation / "note_parts.py"
        path.write_bytes(path.read_bytes() + b"\n")
    elif changed == "shell":
        (inputs.translation / "extra.sh").write_bytes(b"#!/bin/sh\n")
    elif changed == "pair":
        (inputs.english / "a.txt").write_bytes(b"a\n")
    elif changed == "czech_pair":
        write_cohort(inputs.czech, {"a": "č b\n"}, language="cs")
    elif changed == "revision":
        config = json.loads(inputs.stage.read_bytes())
        config["representations"][0]["revision"] = "f" * 40
        inputs.stage.write_text(json.dumps(config), encoding="utf-8")
    else:
        original_version = hf_tokenizers.version
        monkeypatch.setattr(
            hf_tokenizers,
            "version",
            lambda package: (
                "changed" if package == changed else original_version(package)
            ),
        )
    assert eda_note_tokens.run(paths=inputs, environ={}) is True
    assert old != (inputs.out / "tokens/cache.json").read_bytes()


def test_cache_key_tracks_directory_after_file_source(inputs: NoteTokensPaths) -> None:
    """Změna adresáře za souborovým zdrojem zneplatní klíč cache."""
    views = {
        table: inputs.parquet / f"{table}.parquet"
        for table in ("discharge", "radiology")
    }
    sources = {
        "lexicon": inputs.lexicon,
        "english": inputs.english,
        "czech": inputs.czech,
        "translation": inputs.translation,
    }
    encoders = load_stage_config(inputs.stage).encoders
    before = tokens_key(views, sources, encoders)

    (inputs.english / "a.txt").write_bytes(b"changed")

    assert tokens_key(views, sources, encoders) != before


def test_guard_precedes_hashing_and_parquet_open(
    inputs: NoteTokensPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bez značky syntetiky se neotevře ani nehashuje žádný parquet."""
    (inputs.parquet / "synthetic.json").unlink()
    digest, reader = Mock(), Mock()
    monkeypatch.setattr(note_tokens_table, "file_sha256", digest)
    monkeypatch.setattr(pq, "ParquetFile", reader)
    with pytest.raises(DataAccessError):
        eda_note_tokens.run(paths=inputs, environ={"CLAUDECODE": "1"})
    digest.assert_not_called()
    reader.assert_not_called()
    assert not inputs.out.exists()


def test_sample_excludes_empty_and_keeps_duckdb_hash_order(
    inputs: NoteTokensPaths,
) -> None:
    """Vzorek zachová původní hash pořadí a menší tabulka vrátí všechny neprázdné."""
    database = EdaDatabase(inputs.parquet, {})
    first = next(SampleNoteTexts(database, "discharge").batches())
    assert first == next(SampleNoteTexts(database, "discharge").batches())
    assert {note_id for note_id, _ in first} == {"n1", "n3", "n4"}
    with database.connect() as con:
        assert (
            first
            == con.execute(
                "SELECT note_id, text FROM discharge WHERE coalesce(length(text), 0) > 0 ORDER BY hash(note_id), note_id LIMIT 1000"
            ).fetchall()
        )
        assert con.execute("SELECT hash('n1')").fetchone() == (5454746921843688977,)


def test_sample_has_limit_1000(inputs: NoteTokensPaths) -> None:
    """Tisícovkový limit se uplatní před dočtením textů."""
    path = inputs.parquet / "discharge.parquet"
    pq.write_table(
        pa.table({"note_id": [f"n{i}" for i in range(1005)], "text": ["a"] * 1005}),
        path,
    )
    rows = next(SampleNoteTexts(EdaDatabase(inputs.parquet, {}), "discharge").batches())
    assert len(rows) == 1000


@pytest.mark.parametrize("records_present", [False, True])
def test_translation_import_restores_modules_and_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, records_present: bool
) -> None:
    """Jiná kopie skriptů nesmí sdílet moduly; úklid funguje i po selhání."""
    original = {name: ModuleType(name) for name in ("prepare", "markers", "note_parts")}
    monkeypatch.delitem(sys.modules, "records", raising=False)
    monkeypatch.delitem(sys.modules, "corpus", raising=False)
    if records_present:
        original["records"] = ModuleType("records")
    for name, module in original.items():
        monkeypatch.setitem(sys.modules, name, module)
    path = sys.path[:]
    script = load_translation(REPOSITORY / "translation")
    assert script.model == "google/translategemma-27b-it"
    assert (
        script.window,
        script.split_ratio,
        len(script.revision),
    ) == (2048, 2.2, 40)
    assert sys.path == path
    assert all(sys.modules[name] is module for name, module in original.items())
    assert ("records" in sys.modules) is records_present
    assert "corpus" not in sys.modules
    with pytest.raises(
        InvalidInputError, match=r"^Skripty překladu nelze načíst: FileNotFoundError\.$"
    ):
        load_translation(tmp_path)
    assert sys.path == path
    assert all(sys.modules[name] is module for name, module in original.items())
    assert ("records" in sys.modules) is records_present
    assert "corpus" not in sys.modules


def test_real_script_splitter_handles_fitting_and_divided(
    inputs: NoteTokensPaths,
) -> None:
    """Skutečné PEP 723 dělení pracuje nad tokenizérem bez Hubu."""
    copy_prepare(inputs.translation, window=12, split_ratio=1.0)
    script = load_translation(inputs.translation)
    splitter = ScriptSplitter(script, word_tokenizer())
    assert splitter.fits("a b c")
    assert splitter.split("a b c", REPOSITORY_LEXICON) == NoteSplit("a b c", ("a b c",))
    assert splitter.budget("a b c") == (6, 3)
    assert not splitter.fits("a b c\n\na b c")
    divided = splitter.split("a b c\n\na b c", REPOSITORY_LEXICON)
    assert divided.parts == ("a b c", "a b c")
    assert splitter.split("a b c a b c", REPOSITORY_LEXICON) == NoteSplit(
        "a b c a b c", ("a b c a", "b c")
    )


def test_script_splitter_uses_masked_preparation(
    inputs: NoteTokensPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    """EDA přebírá kontrolu i dělení maskované zprávy z téže kopie přípravy."""
    path = copy_prepare(inputs.translation, window=25, split_ratio=1.0)
    prepare = load_script(path, monkeypatch)
    tokenizer = marker_tokenizer()
    splitter = ScriptSplitter(load_translation(inputs.translation), tokenizer)
    text = "a ___ ___\n\nb ___ ___"
    # Příprava je autoritou EDA; příklad se po maskování do jedné části nevejde.
    assert prepare.fits(tokenizer, text)
    assert splitter.fits(text) is False
    assert splitter.fits(text) == prepare.note_fits(tokenizer, text)
    split = splitter.split(text, REPOSITORY_LEXICON)
    assert split.parts == tuple(prepare.parts(tokenizer, REPOSITORY_LEXICON, text))
    assert split.masked == "a [[1]] [[2]]\n\nb [[3]] [[4]]"


@pytest.mark.parametrize(
    ("missing", "message"),
    [
        ("english", r"^Zpráva nemá protějšek: a\.$"),
        ("czech", r"^Zpráva nemá protějšek: a\.$"),
        ("empty", r"nejsou žádné zprávy"),
        ("unmatched", r"^Zpráva nemá protějšek: b\.$"),
    ],
)
@pytest.mark.usefixtures("cli_args")
def test_parallel_missing_pair_or_empty_is_refused(
    inputs: NoteTokensPaths, missing: str, message: str
) -> None:
    """Chybějící protějšek odmítne run i CLI a uvede note_id."""
    english, czech = inputs.english, inputs.czech
    if missing in {"english", "empty"}:
        (english / "a.txt").unlink()
    if missing in {"czech", "empty"}:
        write_cohort(czech, {}, language="cs")
    if missing == "unmatched":
        (english / "b.txt").write_bytes(b"b")
    with pytest.raises(InvalidInputError, match=message):
        eda_note_tokens.run(paths=inputs, environ={})
    assert eda_note_tokens.main() is ExitCode.REFUSED


def test_interrupted_publication_invalidates_both_keys_and_preserves_features(
    inputs: NoteTokensPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Přerušená skupina nezplatní směs artefaktů a nemění kořenovou cache."""
    out = inputs.out
    out.mkdir()
    sentinel = out / "cache.json"
    sentinel.write_bytes(b'{"key":"features"}')
    before = (sentinel.read_bytes(), sentinel.stat().st_mtime_ns)
    eda_note_tokens.run(paths=inputs, environ={})
    directory = out / "tokens"
    key = json.loads((directory / "cache.json").read_bytes())["key"]
    original = Path.replace

    def interrupted(path: Path, target: Path) -> Path:
        if target.name == "tokenizers.parquet":
            msg = "přerušeno"
            raise OSError(msg)
        return original(path, target)

    (inputs.english / "a.txt").write_bytes(b"a\n")
    monkeypatch.setattr(Path, "replace", interrupted)
    with pytest.raises(InvalidInputError, match="publikovat"):
        eda_note_tokens.run(paths=inputs, environ={})
    assert not is_current(directory, key, ARTIFACT_NAMES)
    assert not (directory / "cache.json").exists()
    assert (sentinel.read_bytes(), sentinel.stat().st_mtime_ns) == before


def test_failed_write_masks_cell(tmp_path: Path) -> None:
    """Neplatné UTF-8 v délkách tokenů se ohlásí jen typem chyby."""
    note = NoteTokens("synthetic\ud800", dict.fromkeys(TOKENIZER_KEYS, 1))
    with (
        pytest.raises(InvalidInputError) as caught,
        ParquetNoteTokens(tmp_path, TOKENIZER_KEYS).writer() as sink,
    ):
        sink.notes("discharge", [note])
    assert str(caught.value) == "Délky tokenů nelze zapsat: UnicodeEncodeError."


def test_empty_writer_preserves_all_schemas(tmp_path: Path) -> None:
    """I prázdná tabulka má čitelné artefakty s kontraktem."""
    with ParquetNoteTokens(tmp_path, TOKENIZER_KEYS).writer():
        pass
    for name, schema in artifacts(TOKENIZER_KEYS):
        table = pq.read_table(tmp_path / name)
        assert table.schema.equals(schema)
        assert table.num_rows == 0


@pytest.mark.parametrize("table", ["discharge", "radiology"])
def test_null_text_is_refused_with_table_name(
    inputs: NoteTokensPaths, table: str
) -> None:
    """NULL není prázdná zpráva; čtečka odmítá obě tabulky stejným kontraktem."""
    path = inputs.parquet / f"{table}.parquet"
    pq.write_table(
        pa.table({"note_id": ["n"], "text": pa.array([None], type=pa.string())}), path
    )
    with pytest.raises(InvalidInputError, match=f"Tabulka {table}.*NULL"):
        list(ParquetNoteTexts(path).batches())


def test_streaming_keeps_order_across_batches(inputs: NoteTokensPaths) -> None:
    """Poslední neúplná dávka zachová prázdnou zprávu i pořadí souboru."""
    path = inputs.parquet / "discharge.parquet"
    ids = [f"n{i}" for i in reversed(range(2001))]
    pq.write_table(pa.table({"note_id": ids, "text": ["a"] * 2000 + [""]}), path)
    eda_note_tokens.run(paths=inputs, environ={})
    rows = pq.read_table(
        inputs.out / "tokens/note_tokens_discharge.parquet"
    ).to_pydict()
    assert rows == {
        "note_id": ids,
        "mmbert": [3] * 2000 + [2],
        "xlmr": [3] * 2000 + [2],
        "mdeberta": [3] * 2000 + [2],
        "translategemma": [1] * 2000 + [0],
    }


def test_strip_only_when_requested() -> None:
    """Adaptér předá ořezaný text včetně nezlomitelných mezer jen překladu."""
    tokenizer = Mock(wraps=word_tokenizer())
    texts = ["  a b \n", "\u00a0a b\u00a0"]
    assert HfTokenLengths(tokenizer, special=False, strip=True).lengths(texts) == [2, 2]
    tokenizer.assert_called_once_with(["a b", "a b"], add_special_tokens=False)
    tokenizer.reset_mock()
    HfTokenLengths(tokenizer, special=True).lengths(texts)
    tokenizer.assert_called_once_with(texts, add_special_tokens=True)


def test_parallel_pairs_by_sorted_note_id(
    inputs: NoteTokensPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Parquet c, a, b se spáruje podle ID a čtení zachová UTF-8 i CRLF."""
    write_cohort(inputs.czech, {"c": "c", "a": "a b č\r\n", "b": "b"}, language="cs")
    (inputs.english / "b.txt").write_bytes(b"b")
    (inputs.english / "c.txt").write_bytes(b"c")
    original = Path.glob

    def shuffled(path: Path, pattern: str) -> list[Path]:
        if path == inputs.english and pattern == "*.txt":
            return [path / name for name in ("b.txt", "c.txt", "a.txt")]
        return list(original(path, pattern))

    monkeypatch.setattr(Path, "glob", shuffled)
    assert read_parallel(inputs.english, inputs.czech) == [
        ("a", "a b\r\n", "a b č\r\n"),
        ("b", "b", "b"),
        ("c", "c", "c"),
    ]


def test_sample_uses_declared_python_limit(
    inputs: NoteTokensPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Limit SQL pochází z jediné deklarace velikosti vzorku v Pythonu."""
    monkeypatch.setattr(note_tokens_sample, "SAMPLE_LIMIT", 2)
    rows = next(SampleNoteTexts(EdaDatabase(inputs.parquet, {}), "discharge").batches())
    assert len(rows) == 2


@pytest.mark.parametrize(
    ("role", "parallel", "expected"),
    [
        ("encoder", False, [5, 2, 5]),
        ("encoder", True, [3, 0, 3]),
        ("translation", False, [3, 0, 2]),
        ("translation", True, [3, 0, 2]),
    ],
)
def test_counter_policy_counts_whitespace_sensitive_tokens(
    role: Literal["encoder", "translation"],
    *,
    parallel: bool,
    expected: list[int],
) -> None:
    """Dvě slova, nový řádek a BOS/EOS dávají ručně pět tokenů encoderu."""
    info = TokenizerInfo(
        "test",
        "model",
        "revision",
        512,
        512,
        role,
        2 if role == "encoder" else 0,
        "test",
    )
    counter = hf_tokenizers.counter_for(info, whitespace_tokenizer(), parallel=parallel)
    assert counter.lengths(["a b c", "", "  a b \n"]) == expected


@pytest.mark.parametrize("invalid", [False, True])
def test_translation_import_cleans_new_modules_and_precedes_decoy(
    inputs: NoteTokensPaths,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    invalid: bool,
) -> None:
    """Import používá sourozenecké markers a uklidí i původně nepřítomné moduly."""
    names = ("prepare", "note_parts", "markers")
    for name in names:
        monkeypatch.delitem(sys.modules, name, raising=False)
    decoy = tmp_path / "decoy"
    decoy.mkdir()
    (decoy / "markers.py").write_text(
        'PLACEHOLDER = "návnada"\ndef mask(text):\n    return text\n', encoding="utf-8"
    )
    monkeypatch.syspath_prepend(str(decoy))
    original_path = sys.path[:]
    prepare = inputs.translation / "prepare.py"
    if invalid:
        prepare.unlink()
        with pytest.raises(
            InvalidInputError,
            match=r"^Skripty překladu nelze načíst: FileNotFoundError\.$",
        ):
            load_translation(inputs.translation)
    else:
        prepare.write_bytes(prepare.read_bytes() + b"\nMODEL = PLACEHOLDER\n")
        script = load_translation(inputs.translation)
        assert script.model == "[[n]]"
    assert not any(name in sys.modules for name in names)
    assert sys.path == original_path


@pytest.fixture
def cli_args(inputs: NoteTokensPaths, monkeypatch: pytest.MonkeyPatch) -> None:
    """Předá CLI výhradně explicitní syntetické cesty fixtury."""
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mediparse-eda-note-tokens",
            "--parquet",
            str(inputs.parquet),
            "--out",
            str(inputs.out),
            "--root",
            str(inputs.translation.parent),
        ],
    )


def test_tokenizer_loading_preserves_revision() -> None:
    """Načtení předá model i pevnou revizi a vrátí získaný tokenizér."""
    model, revision = "synthetic/tokenizer", "a" * 40
    tokenizer = Mock()
    with patch(
        "transformers.AutoTokenizer.from_pretrained", return_value=tokenizer
    ) as loader:
        assert hf_tokenizers.load_tokenizer(model, revision) is tokenizer
    loader.assert_called_once_with(model, revision=revision)


def test_tokenizer_loading_error_preserves_model_revision_and_type() -> None:
    """Chyba načtení obsahuje model, revizi a skutečný typ výjimky."""
    model, revision = "synthetic/tokenizer", "b" * 40
    message = f"Tokenizér {model}@{revision} nelze načíst: OSError."
    with (
        patch("transformers.AutoTokenizer.from_pretrained", side_effect=OSError),
        pytest.raises(InvalidInputError, match=f"^{re.escape(message)}$"),
    ):
        hf_tokenizers.load_tokenizer(model, revision)


def test_missing_tokenizer_is_refused_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Chybějící model je doménová chyba s modelem a revizí i bez Hubu."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)
    model, revision = "neexistuje/model", "0" * 40
    message = re.escape(f"Tokenizér {model}@{revision} nelze načíst:")
    with pytest.raises(InvalidInputError, match=message):
        hf_tokenizers.load_tokenizer(model, revision)


@pytest.mark.parametrize("error", [ValueError, TypeError])
def test_tokenization_error_is_translated(error: type[Exception]) -> None:
    """Chyba knihovny nepropustí text zprávy do doménové hlášky."""
    tokenizer = Mock(side_effect=error("zkonstruovaná chyba tokenizéru"))
    with pytest.raises(
        InvalidInputError, match=rf"^Tokenizace selhala: {error.__name__}\.$"
    ):
        HfTokenLengths(tokenizer, special=True).lengths(["a"])


@pytest.mark.usefixtures("cli_args")
def test_missing_radiology_is_refused(
    inputs: NoteTokensPaths, caplog: pytest.LogCaptureFixture
) -> None:
    """Chybějící tabulka má stejnou přesnou chybu v run i CLI."""
    (inputs.parquet / "radiology.parquet").unlink()
    message = "V adresáři tabulek chybí radiology.parquet."
    with pytest.raises(InvalidInputError, match=f"^{re.escape(message)}$"):
        eda_note_tokens.run(paths=inputs, environ={})
    assert eda_note_tokens.main() is ExitCode.REFUSED
    assert message in caplog.text


def test_invalid_parallel_utf8_names_file(inputs: NoteTokensPaths) -> None:
    """Vadný UTF-8 pár se odmítne se jménem souboru a bez jeho obsahu."""
    (inputs.english / "a.txt").write_bytes(b"\xff")
    with pytest.raises(
        InvalidInputError,
        match=r"^Syntetický pár a\.txt nelze přečíst: UnicodeDecodeError\.$",
    ):
        read_parallel(inputs.english, inputs.czech)


def test_unreadable_cache_input_is_translated(
    inputs: NoteTokensPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Chyba čtení vstupu klíče se odmítne před načtením tokenizérů."""
    original = Path.read_bytes

    def unreadable(path: Path) -> bytes:
        if path == inputs.czech:
            msg = "zkonstruovaná chyba čtení"
            raise OSError(msg)
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", unreadable)
    with pytest.raises(
        InvalidInputError, match=r"^Vstup klíče cache nelze přečíst: OSError\.$"
    ):
        eda_note_tokens.run(paths=inputs, environ={})


def test_invalid_sample_table_is_refused(inputs: NoteTokensPaths) -> None:
    """Uzavřený seznam zdrojů vzorku odmítne jinou tabulku."""
    source = SampleNoteTexts(EdaDatabase(inputs.parquet, {}), "admissions")
    with pytest.raises(
        InvalidInputError, match=r"^Vzorek musí pocházet z discharge nebo radiology\.$"
    ):
        next(source.batches())


def test_sample_query_error_is_translated(inputs: NoteTokensPaths) -> None:
    """Chybějící sloupec text v syntetické tabulce má doménovou chybu."""
    pq.write_table(pa.table({"note_id": ["n1"]}), inputs.parquet / "discharge.parquet")
    source = SampleNoteTexts(EdaDatabase(inputs.parquet, {}), "discharge")
    with pytest.raises(
        InvalidInputError, match=r"^Vzorek discharge nelze číst: BinderException\.$"
    ):
        next(source.batches())


@pytest.mark.parametrize(
    ("batches", "expected"),
    [
        ([[("a", "a")], [("b", "b"), ("c", "c")]], 5),
        ([], 0),
    ],
)
def test_measure_returns_total_across_tables_and_batches(
    batches: list[list[tuple[str, str]]],
    expected: int,
) -> None:
    """Tři zprávy ve dvou dávkách a dvě ve druhé tabulce dávají dohromady pět."""
    discharge, radiology = Mock(), Mock()
    discharge.batches.return_value = batches
    radiology.batches.return_value = [[("d", "d"), ("e", "e")]] if batches else []
    counter = Mock()
    counter.lengths.side_effect = lambda texts: [1] * len(texts)
    use_case = MeasureNoteTokens(
        texts={"discharge": discharge, "radiology": radiology},
        samples={},
        counters=(("test", counter),),
        parallel_tokenizers=(),
        splitter=FakeSplitter(),
        sink=Mock(),
        lexicon=REPOSITORY_LEXICON,
    )
    assert use_case.run([]) == expected


def test_cli_uses_repository_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """CLI vyžaduje jen proměnlivé cesty tabulek a cache."""
    monkeypatch.chdir(REPOSITORY)
    monkeypatch.setattr(
        sys,
        "argv",
        ["mediparse-eda-note-tokens", "--parquet", "tables", "--out", "cache"],
    )
    run = Mock()
    monkeypatch.setattr(eda_note_tokens, "run", run)
    assert eda_note_tokens.main() is ExitCode.OK
    assert run.call_args.kwargs["paths"] == NoteTokensPaths(
        parquet=Path("tables"),
        out=Path("cache"),
        translation=Path("translation"),
        english=Path("resources/synthetic/en"),
        czech=Path("resources/synthetic/cs.parquet"),
        lexicon=Path("config/section_headers.json"),
        stage=Path("config/stage_transformers.json"),
    )


def test_whitespace_note_writes_one_part(
    inputs: NoteTokensPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Skutečné dělení zapíše jednu část zprávy tvořené jen bílými znaky."""
    pq.write_table(
        pa.table({"note_id": ["blank"], "text": ["  \n"]}),
        inputs.parquet / "discharge.parquet",
    )
    monkeypatch.setattr(note_tokenization, "ScriptSplitter", ScriptSplitter)
    assert eda_note_tokens.run(paths=inputs, environ={})
    rows = pq.read_table(inputs.out / "tokens/translation_parts.parquet").to_pylist()
    assert [row for row in rows if row["note_table"] == "discharge"] == [
        {
            "note_table": "discharge",
            "note_id": "blank",
            "part": 1,
            "prompt_tokens": 3,
            "source_tokens": 0,
            "mid_section": False,
        }
    ]


def test_invalid_lexicon_precedes_tokenizer_loading(
    inputs: NoteTokensPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Neplatný lexikon odmítne vstup ještě před načítáním tokenizérů."""
    inputs.lexicon.write_text("{}", encoding="utf-8")
    loader = Mock(return_value=word_tokenizer())
    monkeypatch.setattr(note_tokenization, "load_tokenizer", loader)
    with pytest.raises(InvalidInputError):
        eda_note_tokens.run(paths=inputs, environ={})
    loader.assert_not_called()


def test_measurement_tokenizers_load_with_fixed_model_revisions(
    inputs: NoteTokensPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Načtené tokenizéry odpovídají deklarovaným modelům a pevným revizím."""
    positions = Mock(return_value=512)
    monkeypatch.setattr(note_tokenization, "load_position_limit", positions)
    loader = Mock(return_value=word_tokenizer())
    monkeypatch.setattr(note_tokenization, "load_tokenizer", loader)

    encoders = load_stage_config(inputs.stage).encoders
    note_tokenization.HfTokenization(inputs.translation, encoders).load()

    assert loader.call_args_list == [
        call("jhu-clsp/mmBERT-base", "c5955035435e2bf121cde7f3c8863ef52ff35d82"),
        call("FacebookAI/xlm-roberta-base", "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089"),
        call("microsoft/mdeberta-v3-base", "a0484667b22365f84929a935b5e50a51f71f159d"),
        call(
            "google/translategemma-27b-it", "7d10f0b72f89a2d0f268cea30727d8b77c0d25c2"
        ),
    ]
    assert positions.call_args_list == [
        call("jhu-clsp/mmBERT-base", "c5955035435e2bf121cde7f3c8863ef52ff35d82"),
        call("FacebookAI/xlm-roberta-base", "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089"),
        call("microsoft/mdeberta-v3-base", "a0484667b22365f84929a935b5e50a51f71f159d"),
    ]


def test_script_splitter_prefers_section_boundary(inputs: NoteTokensPaths) -> None:
    """Adaptér používá sekce i souvislé číslování značek z přípravy."""
    copy_prepare(inputs.translation, window=25, split_ratio=1.0)
    splitter = ScriptSplitter(load_translation(inputs.translation), word_tokenizer())
    assert splitter.split(SECTION_NOTE, REPOSITORY_LEXICON) == NoteSplit(
        MASKED_SECTION_NOTE, SECTION_PARTS
    )


def test_trials_change_preserves_cache(inputs: NoteTokensPaths) -> None:
    """Počet pokusů ladění neovlivní délky tokenů."""
    assert eda_note_tokens.run(paths=inputs, environ={})
    config = json.loads(inputs.stage.read_bytes())
    config["trials"] += 1
    inputs.stage.write_text(json.dumps(config), encoding="utf-8")
    assert eda_note_tokens.run(paths=inputs, environ={}) is False


@pytest.mark.parametrize(
    ("tokenizer_limit", "positions", "expected"),
    [(512, 514, 512), (10**30, 512, 512), (8192, 8192, 8192)],
)
def test_model_length_takes_smaller_limit(
    tokenizer_limit: int, positions: int, expected: int
) -> None:
    """Minimum řeší padding XLM-R i nedeklarovaný limit mDeBERTa."""
    tokenizer = Mock(model_max_length=tokenizer_limit)
    assert hf_tokenizers.model_length(tokenizer, positions) == expected


def test_position_limit_loading_preserves_revision() -> None:
    """Config dostane pevný model a revizi a dodá svůj limit pozic."""
    model, revision = "synthetic/config", "c" * 40
    with patch(
        "transformers.AutoConfig.from_pretrained",
        return_value=Mock(max_position_embeddings=8192),
    ) as loader:
        assert hf_tokenizers.load_position_limit(model, revision) == 8192
    loader.assert_called_once_with(model, revision=revision)


@pytest.mark.parametrize("error", [OSError, ValueError])
def test_position_limit_loading_translates_error(error: type[Exception]) -> None:
    """Chyba configu zachová model, revizi a typ bez obsahu chyby Hubu."""
    model, revision = "synthetic/config", "d" * 40
    message = f"Config {model}@{revision} nelze načíst: {error.__name__}."
    with (
        patch(
            "transformers.AutoConfig.from_pretrained",
            side_effect=error("syntetická chyba"),
        ),
        pytest.raises(InvalidInputError, match=f"^{re.escape(message)}$"),
    ):
        hf_tokenizers.load_position_limit(model, revision)


def test_parallel_missing_czech_parquet_is_refused(inputs: NoteTokensPaths) -> None:
    """Chybějící tabulku odmítne čtenář kohorty jako chybný vstup."""
    inputs.czech.unlink()

    with pytest.raises(InvalidInputError, match="neexistuje"):
        read_parallel(inputs.english, inputs.czech)
