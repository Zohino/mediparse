"""Parita skriptů translation/ s doménou: tytéž vstupy projdou skriptem i doménou stejně.

Testy propojují chování skládání a sběru ve skriptech s doménovou kontrolou
provenance a agregací pilotu.
"""

from __future__ import annotations

import json
import sys
import typing
from datetime import datetime
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, Final

import pyarrow.parquet as pq
import pytest

from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.note import note_id
from mediparse.domain.note_text import deid_markers
from mediparse.domain.translation_corpus import restored_markers
from mediparse.domain.translation_pilot import DefectCount, pilot_rows
from mediparse.domain.translation_plan import Filling, Masking
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.entrypoints.translation_corpus import run
from mediparse.infrastructure.collected_translation_workdir import (
    CollectedTranslationWorkdir,
)
from mediparse.infrastructure.note_texts_parquet import NoteTextTable
from mediparse.infrastructure.translation_pilot_workdir import (
    read_pilot_workdir,
)
from mediparse.infrastructure.translation_script import load_translation
from mediparse.infrastructure.translation_workdir import (
    BATCHES_NAME,
    DEFECTS_NAME,
    OUTPUTS_NAME,
    QUARANTINE_NAME,
    REQUESTS_NAME,
    RUNS_NAME,
    TranslationOutput,
    TranslationRequest,
    note_parts,
    read_plan,
    record_files,
)
from mediparse.synthetic.domain.translation_consistency import (
    binding_violations,
)
from mediparse.synthetic.infrastructure.translation_workdir import TranslationWorkdir
from tests.support import (
    TRANSLATION,
    fixed_revision,
    load_script,
    mark_synthetic,
    plan_header,
)
from tests.workdir_support import (
    LAST_START,
    batch_line,
    collect_argv,
    output,
    read_plan_lines,
    request,
    run_base,
    run_line,
    write_cohort,
    write_lines,
    write_plan_lines,
    write_single_part_workdir,
    write_workdir,
)

if TYPE_CHECKING:
    from pathlib import Path

LINE_BREAKS: Final = {"U+2028": "\u2028", "U+0085": "\x85"}


@pytest.fixture
def collect(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Načte skript collect.

    Returns:
        Načtený modul.
    """
    return load_script(TRANSLATION / "collect.py", monkeypatch)


def _write_notes(
    tmp_path: Path, notes: dict[str, tuple[str, str]]
) -> tuple[Path, Path]:
    """Pracovní adresář s výstupy s ensure_ascii=False a prázdným řádkem mezi záznamy.

    Args:
        tmp_path: Kořen testu.
        notes: note_id → dvojice anglický originál a text výstupu překladu.

    Returns:
        Dvojice (pracovní adresář, tabulka originálů).
    """
    english = tmp_path / "en.parquet"
    write_cohort(english, {note_id: source for note_id, (source, _) in notes.items()})
    workdir = tmp_path / "work"
    write_single_part_workdir(workdir, notes)
    lines = (
        json.dumps(output(f"key-{note_id}", text, LAST_START), ensure_ascii=False)
        for note_id, (_, text) in notes.items()
    )
    (workdir / "outputs.jsonl").write_text("\n\n".join(lines) + "\n", encoding="utf-8")
    return workdir, english


def _collect(
    collect: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    workdir: Path,
    english: Path,
) -> tuple[int, Path]:
    target = workdir.parent / "cs.parquet"
    monkeypatch.setattr(sys, "argv", collect_argv(workdir, english, target))
    return collect.main(), target


@pytest.mark.parametrize("separator", LINE_BREAKS.values(), ids=LINE_BREAKS.keys())
def test_json_lines_with_unicode_line_breaks_are_read_alike(
    records: ModuleType,
    collect: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    separator: str,
) -> None:
    """Znak U+2028 či U+0085 uvnitř textu výstupu a prázdný řádek čtení nerozlomí."""
    texts = {"n1": f"první{separator}řádek\n", "n2": "druhá\n"}
    notes = {note_id: ("A\n", text) for note_id, text in texts.items()}
    workdir, english = _write_notes(tmp_path, notes)

    read = list(records.read_records(workdir / "outputs.jsonl"))
    code, target = _collect(collect, monkeypatch, workdir, english)
    domain = TranslationWorkdir(workdir).notes()

    assert [record["text"] for record in read] == list(texts.values())
    assert code == 0
    assert pq.read_table(target).column("note_id").to_pylist() == ["n1", "n2"]
    assert [note.parts for note in domain] == [(text,) for text in texts.values()]
    assert (
        binding_violations(
            domain,
            dict.fromkeys(texts, "A\n"),
            {row["note_id"]: row["text"] for row in pq.read_table(target).to_pylist()},
        )
        == ()
    )


def test_batch_record_sums_tokens_and_truncation(translate: ModuleType) -> None:
    """Dvě části dávají osm tokenů promptu, devět výstupu a jedno zkrácení."""
    batch = [{"prompt_token_ids": [0] * 3}, {"prompt_token_ids": [0] * 5}]
    results = [
        SimpleNamespace(
            outputs=[SimpleNamespace(token_ids=[0] * 7, finish_reason="stop")]
        ),
        SimpleNamespace(
            outputs=[SimpleNamespace(token_ids=[0] * 2, finish_reason="length")]
        ),
    ]
    assert translate.batch_record(
        list(zip(batch, results, strict=True)), "2026-11-28T10:00:00.000000+00:00", 1.5
    ) == {
        "run": "2026-11-28T10:00:00.000000+00:00",
        "requests": 2,
        "seconds": 1.5,
        "prompt_tokens": 8,
        "output_tokens": 9,
        "truncated": 1,
    }


@pytest.fixture
def measured_llm(
    translate: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> SimpleNamespace:
    """Nahradí paměť zařízení a konfiguraci enginu ručním orákulem.

    Returns:
        Engine s kapacitou cache a limity plánovače.
    """
    monkeypatch.setattr(
        translate.torch,
        "cuda",
        SimpleNamespace(mem_get_info=lambda: (10_000_000_000, 95_200_000_000)),
        raising=False,
    )
    return SimpleNamespace(
        llm_engine=SimpleNamespace(
            vllm_config=SimpleNamespace(
                cache_config=SimpleNamespace(
                    kv_cache_size_tokens=120000, kv_cache_max_concurrency=58.6
                ),
                scheduler_config=SimpleNamespace(
                    max_num_seqs=1024, max_num_batched_tokens=16384
                ),
            )
        )
    )


def test_load_metrics_reads_device_kv_cache_and_scheduler(
    translate: ModuleType,
    measured_llm: SimpleNamespace,
) -> None:
    """Paměť celého zařízení je 95,2 minus 10,0, tedy 85,2 GB."""
    assert translate.load_metrics(measured_llm, 300.0004) == {
        "loaded_seconds": 300.0,
        "memory_used_gb": 85.2,
        "kv_cache_tokens": 120000,
        "kv_cache_max_concurrency": 58.6,
        "max_num_seqs": 1024,
        "max_num_batched_tokens": 16384,
    }


@pytest.mark.parametrize("value", ["0", "-1"])
def test_batch_option_rejects_non_positive(translate: ModuleType, value: str) -> None:
    """Velikost dávky musí být kladná."""
    with pytest.raises(SystemExit):
        translate._parser().parse_args(["--batch", value])


def test_batch_option_accepts_one(translate: ModuleType) -> None:
    """Jednička je nejmenší povolená velikost dávky."""
    assert translate._parser().parse_args(["--batch", "1"]).batch == 1


def test_pilot_reads_records_written_by_translate(
    translate: ModuleType,
    measured_llm: SimpleNamespace,
    tmp_path: Path,
) -> None:
    """Skutečné zapisovače metrik produkují formát přijatý agregátorem."""
    requests = [request("n1", "k1", "syntetika"), request("n2", "k1", "syntetika")]
    digest = write_workdir(
        tmp_path,
        requests,
        [],
        [output("k1", "překlad", LAST_START)],
    )
    source = tmp_path / "en.parquet"
    NoteTextTable(source).write([("n1", "syntetika"), ("n2", "syntetika")])
    mark_synthetic(tmp_path)
    results = [
        SimpleNamespace(
            outputs=[SimpleNamespace(token_ids=[1, 2], finish_reason="stop")]
        )
    ]
    run = {
        **run_base(LAST_START, digest),
        "batch": 25,
        "filling": "continuous",
        **translate.load_metrics(measured_llm, 300.0),
    }
    batch = translate.batch_record([(requests[0], results[0])], LAST_START, 1.5)
    (tmp_path / "runs.jsonl").write_text(json.dumps(run), encoding="utf-8")
    (tmp_path / "batches.jsonl").write_text(json.dumps(batch), encoding="utf-8")
    workdir = read_pilot_workdir(
        tmp_path, NoteTextTable(source), load_translation(TRANSLATION)
    )
    assert workdir.runs[0].batch == 25
    assert workdir.runs[0].filling == "continuous"
    assert workdir.batches[0].requests == 1
    assert workdir.unique_requests == 1
    pilot_rows((workdir,))


@pytest.fixture
def markers(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Načte skript markers.

    Returns:
        Načtený modul.
    """
    return load_script(TRANSLATION / "markers.py", monkeypatch)


MARKER_TEXTS: Final = [
    "___",
    "______",
    "____ year old",
    "__",
    "x___y",
    "a ___ b ___",
    "[[1]]",
    "[[ 2 ]]",
    "[[10]]",
    "[[x]]",
    "[[1]] a ___",
    "____ x",
    "[[ 2 ]]___",
    "[[1]] a [[2]] ___",
    "",
]


@pytest.mark.parametrize("text", MARKER_TEXTS)
def test_marker_count_matches_domain(markers: ModuleType, text: str) -> None:
    """Skript a doména poznají značku ___ ve stejných textech."""
    assert len(markers.MARKER.findall(text)) == deid_markers(text)


@pytest.mark.parametrize("text", MARKER_TEXTS)
def test_restore_matches_domain(markers: ModuleType, text: str) -> None:
    """Obnova [[n]] na ___ dopadne ve skriptu i v doméně stejně."""
    assert markers.restore(text) == restored_markers(text)
    assert markers.restored_blanks(text) == deid_markers(restored_markers(text))


def test_masking_placeholder_is_the_only_domain_masking(markers: ModuleType) -> None:
    """Hodnota, kterou skript zapisuje do plánu, je jediná, kterou provenance zná."""
    assert typing.get_args(Masking.__value__) == (markers.PLACEHOLDER,)


SPLIT_SOURCE: Final = "A ___\n\nB ___\n"


@pytest.mark.parametrize("literal_blanks", [False, True], ids=["numbered", "literal"])
def test_collected_split_note_is_accepted_by_provenance(
    collect: ModuleType,
    markers: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    literal_blanks: bool,
) -> None:
    """Rozdělená zpráva s výstupy mimo pořadí a mezerami se složí, jak ji čeká doména."""
    first, second = ("první [[1]]  \nvnitřní řádek  \n", "  druhá [[2]]\n\n")
    if literal_blanks:
        first, second = markers.restore(first), markers.restore(second)
    english = tmp_path / "en.parquet"
    write_cohort(english, {"n1": SPLIT_SOURCE})
    workdir = tmp_path / "work"
    write_workdir(
        workdir,
        [
            request("n1", "n1/1", SPLIT_SOURCE, request_id="n1/1"),
            request("n1", "n1/2", SPLIT_SOURCE, request_id="n1/2"),
        ],
        [run_line(LAST_START, "0" * 64)],
        [output("n1/2", second, LAST_START), output("n1/1", first, LAST_START)],
        markers={"n1/1": 1, "n1/2": 1},
    )

    code, target = _collect(collect, monkeypatch, workdir, english)

    adapter = TranslationWorkdir(workdir)
    assert adapter.translation().setup == plan_header(max_model_len=2048)
    assert code == 0
    assert (
        binding_violations(
            adapter.notes(),
            {"n1": SPLIT_SOURCE},
            {"n1": pq.read_table(target).column("text")[0].as_py()},
            adapter.translation().setup.masking,
        )
        == ()
    )


def test_sampling_budgets_output_and_returns_final_only(
    translate: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Z délky 50 po promptu 10 zbývá 40 tokenů a engine vrací jen hotový výstup."""
    monkeypatch.setattr(translate, "SamplingParams", SimpleNamespace)
    sampling = translate._sampling(
        {"max_model_len": 50, "decoding": {"temperature": 0.0, "stop_token_ids": [1]}},
        {"prompt_token_ids": [0] * 10},
    )
    assert sampling.max_tokens == 40
    assert sampling.output_kind == "final"


@pytest.mark.parametrize(
    ("text", "markers", "ratio"),
    [
        ("Ahoj [[1]]", (1, 0, 0, 1), 0.6),
        ("Ahoj [[1]] [[1]] [[3]]", (1, 1, 1, 1), 17 / 15),
    ],
)
def test_pilot_adapter_measures_masked_note_quality(
    tmp_path: Path,
    text: str,
    markers: tuple[int, int, int, int],
    ratio: float,
) -> None:
    """Zdroj má 15 znaků; značky se měří po obnově."""
    source = tmp_path / "en.parquet"
    NoteTextTable(source).write([("n", "Hi ___ and ___\n")])
    root = tmp_path / "work"
    first = output("k1", text, LAST_START)
    first["finish_reason"] = "length"
    digest = write_workdir(
        root,
        [request("n", key, "Hi ___ and ___\n", request_id=key) for key in ("k1", "k2")],
        [],
        [first, output("k2", "  ", LAST_START)],
        batches=[batch_line(LAST_START, 2)],
        markers={"k1": 2, "k2": 0},
    )
    (root / "runs.jsonl").write_text(
        json.dumps(run_line(LAST_START, digest)), encoding="utf-8"
    )
    workdir = read_pilot_workdir(
        root, NoteTextTable(source), load_translation(TRANSLATION)
    )
    (row,) = pilot_rows((workdir,))
    assert (
        row.parts,
        row.notes_truncated,
        row.empty_parts,
        row.untranslated_parts,
        row.notes_flagged,
    ) == (2, 1, 1, 0, 1)
    assert (
        row.missing_markers,
        row.extra_markers,
        row.duplicated_markers,
        row.notes_marker_problems,
    ) == markers
    assert (row.length_ratio_p5, row.length_ratio_p50, row.length_ratio_p95) == (
        ratio,
        ratio,
        ratio,
    )


@pytest.mark.parametrize(
    ("source", "texts", "content", "digits"),
    [
        (
            "Hello  world\n\n\tend !",
            ("Ahoj  světe", "\n konec "),
            (14, 14),
            (0, 0),
        ),
        ("Pt ___ ok", ("Pac [[1]] ok",), (7, 8), (0, 0)),
        ("BP 120/80, HR 72", ("TK 120/80, TF 72",), (13, 13), (7, 7)),
        ("BP 120/80, HR 72", ("TK 120/80",), (13, 8), (7, 5)),
        ("Pt ___ 5", ("Pac [[1]] 5",), (6, 7), (1, 1)),
    ],
)
def test_pilot_adapter_counts_content_and_digits(
    source: str,
    texts: tuple[str, ...],
    *,
    content: tuple[int, int],
    digits: tuple[int, int],
) -> None:
    """Zkonstruované věty měří obsah i číslice až po obnovení značek."""
    note = load_translation(TRANSLATION).assemble(
        [
            TranslationOutput(
                key=str(index),
                run=datetime.fromisoformat(LAST_START),
                text=text,
                finish_reason="stop",
            )
            for index, text in enumerate(texts)
        ],
        source,
        note_id="synthetic",
        source_sha256="1" * 64,
        parts=[
            {"markers": deid_markers(source) if index == 0 else 0, "content_chars": 1}
            for index in range(len(texts))
        ],
    )
    assert (note.source_content_chars, note.target_content_chars) == content
    assert (note.source_digits, note.target_digits) == digits


def test_pilot_adapter_counts_untranslated_parts() -> None:
    """Adaptér předá doméně počet anglických částí ze skládání."""
    note = load_translation(TRANSLATION).assemble(
        [
            TranslationOutput(
                key="english",
                run=datetime.fromisoformat(LAST_START),
                text="Allergies:\nPenicillin",
                finish_reason="stop",
            )
        ],
        "Allergies:\nPenicillin",
        note_id="synthetic",
        source_sha256="1" * 64,
        parts=[{"markers": 0, "content_chars": 1}],
    )
    assert note.untranslated_parts == 1


def test_collect_reads_all_shard_outputs(
    collect: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Rozdělené části zpráv se složí stejně z jednoho souboru i ze shardů."""
    notes = {"n1": ("A\n", "první\n"), "n2": ("B\n", "druhá\n")}
    workdir, english = _write_notes(tmp_path, notes)
    write_workdir(
        workdir,
        [
            request("n1", "a", "A\n"),
            request("n1", "b", "A\n"),
            request("n2", "a", "B\n"),
        ],
        [],
        [output("a", "první", LAST_START), output("b", "druhá", LAST_START)],
    )
    code, target = _collect(collect, monkeypatch, workdir, english)
    assert code == 0
    whole = pq.read_table(target)
    lines = (workdir / "outputs.jsonl").read_text(encoding="utf-8").splitlines()
    (workdir / "outputs.jsonl").unlink()
    for index, line in enumerate(lines):
        (workdir / f"outputs.{index}-of-2.jsonl").write_text(
            line + "\n", encoding="utf-8"
        )
    target.unlink()
    code, target = _collect(collect, monkeypatch, workdir, english)
    assert code == 0
    assert pq.read_table(target).equals(whole)


def test_filling_choices_match_domain(translate: ModuleType) -> None:
    """CLI a doména přijímají stejné politiky plnění."""
    assert typing.get_args(Filling.__value__) == translate.FILLINGS


def test_pilot_reads_legacy_run_as_fixed(tmp_path: Path) -> None:
    """Běhy pilotů před zavedením filling plnily engine pevně."""
    root, source = _write_notes(tmp_path, {"n1": ("A\n", "překlad")})
    line = json.loads((root / "runs.jsonl").read_text(encoding="utf-8"))
    del line["filling"]
    (root / "batches.jsonl").write_text(
        json.dumps(batch_line(LAST_START, 1)), encoding="utf-8"
    )
    (root / "runs.jsonl").write_text(json.dumps(line), encoding="utf-8")
    workdir = read_pilot_workdir(
        root, NoteTextTable(source), load_translation(TRANSLATION)
    )
    assert workdir.runs[0].filling == "fixed"


def test_pilot_adapter_counts_marker_mismatched_parts(tmp_path: Path) -> None:
    """Počet očekávaný řádkem plánu odhalí chybějící značku části."""
    root, source = _write_notes(tmp_path, {"n1": ("A ___ ___", "a [[1]]")})
    header, row = read_plan_lines(root)
    row["markers"] = 2
    write_plan_lines(root, [header, row])
    (root / "batches.jsonl").write_text(
        json.dumps(batch_line(LAST_START, 1)), encoding="utf-8"
    )
    workdir = read_pilot_workdir(
        root, NoteTextTable(source), load_translation(TRANSLATION)
    )
    assert workdir.notes[0].marker_mismatch_parts == 1


@pytest.mark.parametrize(
    "facts",
    [
        {},
        {"markers": 0},
        {"content_chars": 1},
        *[{"markers": value, "content_chars": 1} for value in (None, 1.5, "1", True)],
        *[
            {"markers": 0, "content_chars": value}
            for value in (None, 1.5, "1", True, 0)
        ],
    ],
)
def test_pilot_refuses_invalid_part_facts(
    tmp_path: Path, facts: dict[str, object]
) -> None:
    """Pilot vyžaduje celočíselná fakta a kladný obsah každé části."""
    root, source = _write_notes(tmp_path, {"n1": ("A", "a")})
    header, row = read_plan_lines(root)
    row.pop("markers")
    row.pop("content_chars")
    row.update(facts)
    write_plan_lines(root, [header, row])
    with pytest.raises(InvalidInputError, match="neodpovídá schématu"):
        read_pilot_workdir(root, NoteTextTable(source), load_translation(TRANSLATION))


def test_pilot_reads_part_marker_counts_in_plan_order(tmp_path: Path) -> None:
    """Dvě a nula značek rozliší načtené počty i jejich pořadí podle plánu."""
    source = tmp_path / "en.parquet"
    text = "A ___ ___\n\nB"
    NoteTextTable(source).write([("n1", text)])
    root = tmp_path / "work"
    write_workdir(
        root,
        [request("n1", part, text, request_id=part) for part in ("n1/1", "n1/2")],
        [],
        [output("n1/2", "b", LAST_START), output("n1/1", "a [[1]] [[2]]", LAST_START)],
        markers={"n1/1": 2, "n1/2": 0},
        batches=[batch_line(LAST_START, 2)],
    )
    workdir = read_pilot_workdir(
        root, NoteTextTable(source), load_translation(TRANSLATION)
    )
    assert workdir.notes[0].marker_mismatch_parts == 0


def test_pilot_reads_part_content_chars_in_plan_order(tmp_path: Path) -> None:
    """Obrácené pořadí faktů rozliší poměry 1,0 a 0,5 podle plánu."""
    source = tmp_path / "en.parquet"
    text = "patient " * 60
    NoteTextTable(source).write([("n1", text)])
    root = tmp_path / "work"
    write_workdir(
        root,
        [request("n1", part, text, request_id=part) for part in ("n1/1", "n1/2")],
        [],
        [output(part, "pacient " * 20, LAST_START) for part in ("n1/2", "n1/1")],
        content_chars={"n1/2": 280, "n1/1": 140},
        batches=[batch_line(LAST_START, 2)],
    )
    workdir = read_pilot_workdir(
        root, NoteTextTable(source), load_translation(TRANSLATION)
    )
    assert workdir.notes[0].part_content_ratios == (1.0, 0.5)
    assert workdir.notes[0].content_outlier_parts == 1


def test_pilot_preserves_plan_masking(tmp_path: Path) -> None:
    """Maskování zapsané v plánu se předá doménovému pracovnímu adresáři."""
    root, source = _write_notes(tmp_path, {"n1": ("Name: ___", "Jméno: [[1]]")})
    header, row = read_plan_lines(root)
    row["markers"] = 1
    write_plan_lines(root, [header, row])
    (root / "batches.jsonl").write_text(
        json.dumps(batch_line(LAST_START, 1)), encoding="utf-8"
    )
    workdir = read_pilot_workdir(
        root, NoteTextTable(source), load_translation(TRANSLATION)
    )
    assert workdir.setup.masking == "[[n]]"


def test_core_workdir_names_match_translate_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Jádro sdílí jména i lexikografické pořadí shardů s producentem."""
    records = load_script(TRANSLATION / "records.py", monkeypatch)
    assert (REQUESTS_NAME, OUTPUTS_NAME, RUNS_NAME, BATCHES_NAME) == (
        records.REQUESTS,
        records.OUTPUTS,
        records.RUNS,
        records.BATCHES,
    )
    assert (QUARANTINE_NAME, DEFECTS_NAME) == (records.QUARANTINE, records.DEFECTS)
    for name in (records.OUTPUTS, records.RUNS, records.BATCHES):
        for shard in reversed(range(13)):
            records.shard_file(tmp_path, name, shard, 13).touch()
        (tmp_path / name).touch()
        found = record_files(tmp_path, name)
        assert found == records.record_files(tmp_path, name)
        assert found[1:] == sorted(found[1:])


def test_core_and_collect_take_same_output_for_sharded_key(
    tmp_path: Path, collect: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sběr i jádro použijí novější výstup ze shardu."""
    root, source = _write_notes(tmp_path, {"n1": ("A", "stará")})
    (root / "outputs.1-of-2.jsonl").write_text(
        json.dumps(output("key-n1", "nová", LAST_START)) + "\n", encoding="utf-8"
    )
    _, requests = read_plan(root, TranslationRequest)
    _, found = next(note_parts(root, requests))
    code, target = _collect(collect, monkeypatch, root, source)
    assert code == 0
    assert (
        pq.read_table(target).column("text").to_pylist()
        == ["".join(o.text for o in found) + "\n"]
        == ["nová\n"]
    )


def test_collect_quarantine_feeds_corpus_summary(
    tmp_path: Path, collect: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Skutečný sběr předá provenance karanténu i text bez rozdílu."""
    first, second = (note_id(90000001, k) for k in (1, 2))
    root, source = _write_notes(
        tmp_path,
        {
            first: ("Pacient ___ přijat.", "Pacient [[1]] přijat."),
            second: ("Patient was admitted.", "Pacient byl přijat do nemocnice."),
        },
    )
    plan = read_plan_lines(root)
    plan[1]["markers"] = 1
    write_plan_lines(root, plan)
    rows = [
        output(f"key-{first}", "Pacient [[1]] přijat.", LAST_START),
        {
            **output(f"key-{second}", "Pacient byl přijat do nemocnice.", LAST_START),
            "finish_reason": "length",
        },
    ]
    write_lines(root / "outputs.jsonl", rows)
    write_lines(root / "batches.jsonl", [batch_line(LAST_START, 2)])
    code, target = _collect(collect, monkeypatch, root, source)
    assert code == 0
    assert pq.read_table(target).column("text").to_pylist() == ["Pacient ___ přijat.\n"]
    assert CollectedTranslationWorkdir(root).quarantine() == {
        second: {"Uříznutý překlad": [second]}
    }
    out = tmp_path / "cohort.json"
    assert (
        run(
            workdir=root,
            source=source,
            target=target,
            out=out,
            environ={},
            revision=fixed_revision,
        )
        is ExitCode.OK
    )
    summary = json.loads(out.read_text(encoding="utf-8"))["summary"]
    assert (summary["quarantined_notes"], summary["translated_notes"]) == (1, 1)


def test_pilot_adapter_reports_defects() -> None:
    """Příklad D předá z adaptéru počty zachované a přečíslované značky."""
    note = load_translation(TRANSLATION).assemble(
        [
            TranslationOutput(
                key="synthetic",
                run=datetime.fromisoformat(LAST_START),
                text="[[1]] a [[3]]",
                finish_reason="stop",
            )
        ],
        "___ and ___",
        note_id="synthetic",
        source_sha256="1" * 64,
        parts=[{"markers": 2, "content_chars": 10}],
    )
    assert set(note.defects) == {
        DefectCount(kind="marker", context="other", outcome="kept", tokens=1),
        DefectCount(kind="marker", context="other", outcome="renumbered", tokens=1),
    }
