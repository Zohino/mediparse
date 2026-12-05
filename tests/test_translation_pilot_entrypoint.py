"""Veřejná tabulka pilotu, provenance a stráž přístupu k pracovním souborům."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pyarrow.parquet as pq
import pytest

from mediparse.entrypoints import translation_pilot
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.entrypoints.translation_pilot import run
from mediparse.infrastructure.note_texts_parquet import NoteTextTable
from mediparse.infrastructure.translation_pilot_workdir import (
    read_pilot_workdir,
)
from mediparse.infrastructure.translation_script import load_translation
from tests.support import REPOSITORY, fixed_revision, mark_synthetic, missing_revision
from tests.workdir_support import (
    LAST_START,
    batch_line,
    output,
    read_plan_lines,
    request,
    run_line,
    write_plan_lines,
    write_workdir,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from mediparse.domain.environment import SourceRevision


def _run(
    workdirs: list[Path],
    tmp_path: Path,
    revision: Callable[[], SourceRevision] = fixed_revision,
) -> tuple[ExitCode, Path, Path, Path]:
    out, manifest = tmp_path / "pilot.parquet", tmp_path / "manifest.json"
    defects = tmp_path / "pilot_defects.parquet"
    code = run(
        workdirs=workdirs,
        source=tmp_path / "source/en.parquet",
        translation=REPOSITORY / "translation",
        out=out,
        defects=defects,
        manifest=manifest,
        environ={"CODEX_THREAD_ID": "test"},
        revision=revision,
    )
    return code, out, manifest, defects


def _save_plan(root: Path, plan: list[dict[str, object]]) -> None:
    digest = write_plan_lines(root, plan)
    run = json.loads((root / "runs.jsonl").read_text(encoding="utf-8"))
    run["requests_sha256"] = digest
    (root / "runs.jsonl").write_text(json.dumps(run), encoding="utf-8")


@pytest.fixture
def workdirs(tmp_path: Path) -> list[Path]:
    """Dvě dávky stejného plánu, označené jako syntetika.

    Returns:
        Adresáře b25 a b256.
    """
    source = tmp_path / "source/en.parquet"
    NoteTextTable(source).write([("n1", "syntetika")])
    mark_synthetic(source.parent)
    roots = [tmp_path / "b25", tmp_path / "b256"]
    for root, batch, filling in zip(
        roots, (25, 256), ("fixed", "continuous"), strict=True
    ):
        digest = write_workdir(
            root,
            [request("n1", "k", "syntetika")],
            [],
            [output("k", f"překlad {batch}", LAST_START)],
            batches=[batch_line(LAST_START, 1)],
        )
        (root / "runs.jsonl").write_text(
            json.dumps(run_line(LAST_START, digest, batch=batch, filling=filling)),
            encoding="utf-8",
        )
        mark_synthetic(root)
    return roots


@pytest.mark.parametrize(
    ("different_plans", "expected_code"),
    [
        ({"max_model_len": 6554}, ExitCode.OK),
        (
            {"decoding": {"temperature": 0.5, "stop_token_ids": [1, 106]}},
            ExitCode.REFUSED,
        ),
    ],
)
def test_pilot_writes_one_row_per_workdir_and_manifest(
    workdirs: list[Path],
    tmp_path: Path,
    different_plans: dict[str, object],
    expected_code: ExitCode,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Schéma je veřejné, hashe pocházejí z bajtů a manifest nese oba běhy."""
    root = workdirs[1]
    plan = read_plan_lines(root)
    plan[0].update(different_plans)
    _save_plan(root, plan)
    code, out, manifest, defects = _run(workdirs, tmp_path)
    assert code is expected_code
    if expected_code is ExitCode.REFUSED:
        assert (
            "Pilot musí obsahovat porovnatelné plány nad stejnými zdroji zpráv."
            in caplog.messages
        )
        assert not defects.exists()
        assert not out.exists()
        assert not manifest.exists()
        return
    assert [(field.name, str(field.type)) for field in pq.read_schema(out)] == [
        ("batch", "int64"),
        ("filling", "string"),
        ("gpu", "string"),
        ("window", "int64"),
        ("max_model_len", "int64"),
        ("notes", "int64"),
        ("parts", "int64"),
        ("mid_section_parts", "int64"),
        ("prompt_tokens", "int64"),
        ("output_tokens", "int64"),
        ("truncated_parts", "int64"),
        ("empty_parts", "int64"),
        ("untranslated_parts", "int64"),
        ("notes_truncated", "int64"),
        ("notes_untranslated", "int64"),
        ("notes_marker_problems", "int64"),
        ("missing_markers", "int64"),
        ("extra_markers", "int64"),
        ("duplicated_markers", "int64"),
        ("marker_mismatch_parts", "int64"),
        ("notes_marker_mismatch", "int64"),
        ("content_outlier_parts", "int64"),
        ("notes_content_outlier", "int64"),
        ("notes_flagged", "int64"),
        ("length_ratio_p5", "double"),
        ("length_ratio_p50", "double"),
        ("length_ratio_p95", "double"),
        ("content_ratio_p5", "double"),
        ("content_ratio_p50", "double"),
        ("content_ratio_p95", "double"),
        ("parts_content_checked", "int64"),
        ("part_content_ratio_min", "double"),
        ("part_content_ratio_p1", "double"),
        ("part_content_ratio_p50", "double"),
        ("part_content_ratio_p99", "double"),
        ("part_content_ratio_max", "double"),
        ("content_shift_p1", "double"),
        ("content_shift_p5", "double"),
        ("content_shift_p50", "double"),
        ("content_shift_p95", "double"),
        ("content_shift_p99", "double"),
        ("digits_delta_p1", "int64"),
        ("digits_delta_p5", "int64"),
        ("digits_delta_p50", "int64"),
        ("notes_digits_lost", "int64"),
        ("notes_digits_below_first", "int64"),
        ("load_seconds", "double"),
        ("translate_seconds", "double"),
        ("memory_used_gb", "double"),
        ("kv_cache_tokens", "int64"),
        ("kv_cache_max_concurrency", "double"),
        ("max_num_seqs", "int64"),
        ("max_num_batched_tokens", "int64"),
        ("parts_per_note_p50", "int64"),
        ("parts_per_note_p95", "int64"),
        ("parts_per_note_max", "int64"),
    ]
    assert pq.read_table(out)["batch"].to_pylist() == [25, 256]
    assert pq.read_table(out)["filling"].to_pylist() == ["fixed", "continuous"]
    assert [field.name for field in pq.read_schema(out) if field.nullable] == [
        "part_content_ratio_min",
        "part_content_ratio_p1",
        "part_content_ratio_p50",
        "part_content_ratio_p99",
        "part_content_ratio_max",
        "kv_cache_tokens",
        "kv_cache_max_concurrency",
    ]
    assert out.read_bytes() != (workdirs[0] / "requests.jsonl").read_bytes()
    saved = json.loads(manifest.read_text(encoding="utf-8"))
    assert saved["results_sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()
    assert saved["requests_sha256"] == [
        hashlib.sha256((root / "requests.jsonl").read_bytes()).hexdigest()
        for root in workdirs
    ]
    assert saved["outputs_sha256"] == [
        hashlib.sha256(
            f"{hashlib.sha256((root / 'outputs.jsonl').read_bytes()).hexdigest()}  outputs.jsonl\n".encode()
        ).hexdigest()
        for root in workdirs
    ]
    assert "parts_sha256" not in saved
    assert "window" not in saved
    assert len(saved["translation_runs"]) == 2
    assert tuple(saved["environment"]["packages"]) == (
        "python",
        "pyarrow",
        "pydantic",
        "lingua-language-detector",
    )
    assert saved["environment"]["source"] == {"commit": "c" * 40, "dirty": False}


@pytest.mark.parametrize("reason", ["invalid", "filling", "real"])
def test_pilot_refuses_invalid_workdir_or_real_data(
    workdirs: list[Path], tmp_path: Path, reason: str
) -> None:
    """Chybná provenance, plnění i neoznačená data skončí před zápisem."""
    root = workdirs[0]
    if reason == "invalid":
        (root / "runs.jsonl").write_text(
            json.dumps(run_line(LAST_START, "f" * 64)), encoding="utf-8"
        )
    elif reason == "filling":
        digest = hashlib.sha256((root / "requests.jsonl").read_bytes()).hexdigest()
        (root / "runs.jsonl").write_text(
            json.dumps(run_line(LAST_START, digest, filling="dynamic")),
            encoding="utf-8",
        )
    else:
        (root / "synthetic.json").unlink()
    code, out, manifest, defects = _run(workdirs, tmp_path)
    assert code is ExitCode.REFUSED
    assert not defects.exists()
    assert not out.exists()
    assert not manifest.exists()


@pytest.mark.parametrize("options", [[], ["--results", "R"]])
def test_main_uses_conventional_outputs(
    monkeypatch: pytest.MonkeyPatch, options: list[str]
) -> None:
    """CLI přijme jméno tabulky, adresáře a zdroj a odvodí výstupy pilotu."""
    monkeypatch.setattr(
        "sys.argv",
        ["command", "translation_window", "a", "b", "--source", "en", *options],
    )
    run = Mock(return_value=ExitCode.OK)
    monkeypatch.setattr(translation_pilot, "run", run)
    assert translation_pilot.main() is ExitCode.OK
    assert run.call_args.kwargs["workdirs"] == [Path("a"), Path("b")]
    assert run.call_args.kwargs["source"] == Path("en")
    assert run.call_args.kwargs["translation"] == Path("translation")
    root = "R" if options else "results"
    assert run.call_args.kwargs["out"] == Path(
        root + "/pilot/translation_window.parquet"
    )
    assert (
        run.call_args.kwargs["defects"]
        == Path(root) / "pilot/translation_window_defects.parquet"
    )
    assert run.call_args.kwargs["manifest"] == Path(
        root + "/pilot/translation_window_manifest.json"
    )


def test_unreadable_revision_is_refused_before_table(
    workdirs: list[Path], tmp_path: Path
) -> None:
    """Nečitelná revize odmítne pilot před zápisem veřejné tabulky i manifestu."""
    code, out, manifest, defects = _run(workdirs, tmp_path, revision=missing_revision)
    assert code is ExitCode.REFUSED
    assert not defects.exists()
    assert not out.exists()
    assert not manifest.exists()


def _missing_output(tmp_path: Path) -> None:
    (tmp_path / "b25/outputs.jsonl").write_text("", encoding="utf-8")


def _missing_text(tmp_path: Path) -> None:
    (tmp_path / "b25/outputs.jsonl").write_text(
        json.dumps({"key": "k", "run": LAST_START, "private": "private-text"}),
        encoding="utf-8",
    )


def _changed_source(tmp_path: Path) -> None:
    NoteTextTable(tmp_path / "source/en.parquet").write([("n1", "changed")])


def _missing_source(tmp_path: Path) -> None:
    (tmp_path / "source/en.parquet").unlink()


def _missing_note(tmp_path: Path) -> None:
    NoteTextTable(tmp_path / "source/en.parquet").write([("n0", "syntetika")])


def _corrupt_source(tmp_path: Path) -> None:
    (tmp_path / "source/en.parquet").write_bytes(b"\xff")


def _empty_source(tmp_path: Path) -> None:
    NoteTextTable(tmp_path / "source/en.parquet").write([("n1", "")])
    root = tmp_path / "b25"
    plan = read_plan_lines(root)
    plan[1]["source_sha256"] = hashlib.sha256(b"").hexdigest()
    _save_plan(root, plan)


def _inconsistent_markers(tmp_path: Path) -> None:
    root = tmp_path / "b25"
    plan = read_plan_lines(root)
    plan[1]["markers"] = 1
    _save_plan(root, plan)


def _unknown_masking(tmp_path: Path) -> None:
    root = tmp_path / "b25"
    plan = read_plan_lines(root)
    plan[0]["masking"] = "private-text"
    _save_plan(root, plan)


@pytest.mark.parametrize(
    ("prepare", "cause"),
    [
        (_missing_output, "Chybí výstup překladu"),
        (_missing_text, "neodpovídá schématu"),
        (_changed_source, "jiný otisk"),
        (_missing_source, "nelze přečíst"),
        (_corrupt_source, "nelze přečíst"),
        (_missing_note, "nelze přečíst"),
        (_empty_source, "jiný otisk"),
        (_unknown_masking, "neodpovídá schématu"),
        (_inconsistent_markers, "Počet značek plánu neodpovídá zdroji"),
    ],
)
def test_pilot_refuses_invalid_quality_inputs_without_text_or_ids(
    workdirs: list[Path],
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    prepare: Callable[[Path], None],
    cause: str,
) -> None:
    """Vadný vstup se odmítne ze správné příčiny bez textu zprávy nebo ID."""
    prepare(tmp_path)
    code, out, manifest, defects = _run(workdirs, tmp_path)
    assert code is ExitCode.REFUSED
    assert cause in caplog.text
    assert not defects.exists()
    assert not out.exists()
    assert not manifest.exists()
    assert "n1" not in caplog.text
    assert "private-text" not in caplog.text
    assert "překlad 25" not in caplog.text
    assert "překlad 256" not in caplog.text


def test_source_guard_checks_source_itself_before_reading(
    workdirs: list[Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Značka rodiče neopravňuje čtení neoznačeného adresáře zdroje."""
    (tmp_path / "source/synthetic.json").unlink()
    mark_synthetic(tmp_path)
    reader = Mock(side_effect=AssertionError("Zdroj se nesmí číst"))
    monkeypatch.setattr(translation_pilot, "load_translation", reader)
    code, out, _, defects = _run(workdirs, tmp_path)
    assert code is ExitCode.REFUSED
    assert not defects.exists()
    assert not out.exists()
    reader.assert_not_called()


def test_help_explains_workdir_baseline(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Nápověda u adresářů vysvětluje význam jejich pořadí."""
    monkeypatch.setattr("sys.argv", ["mediparse-translation-pilot", "--help"])
    assert translation_pilot.main() is ExitCode.OK
    arguments = capsys.readouterr().out.split("Arguments", 1)[1]
    assert "První adresář" in arguments


def test_pilot_mid_section_parts_sum_request_flags(tmp_path: Path) -> None:
    """Tři příznaky true, false, true dají ručně sečtené dvě části."""
    source = tmp_path / "source/en.parquet"
    NoteTextTable(source).write([("n1", "syntetika")])
    root = tmp_path / "work"
    write_workdir(
        root,
        [request("n1", f"k{i}", "syntetika", request_id=f"n1/{i}") for i in range(3)],
        [],
        [output(f"k{i}", "překlad", LAST_START) for i in range(3)],
        batches=[],
        mid_section={"n1/0": True, "n1/1": False, "n1/2": True},
    )
    workdir = read_pilot_workdir(
        root, NoteTextTable(source), load_translation(REPOSITORY / "translation")
    )
    assert workdir.mid_section_parts == 2


def test_pilot_writes_defects_table_consistent_with_pilot(tmp_path: Path) -> None:
    """Ruční počty dvou adresářů odpovídají hlavní tabulce i otisku manifestu."""
    source = "Dr. ___ ___ 5"
    source_path = tmp_path / "source/en.parquet"
    NoteTextTable(source_path).write([("n1", source)])
    mark_synthetic(source_path.parent)
    roots = [tmp_path / "first", tmp_path / "second"]
    for root, text in zip(roots, ("[[1]] 5", "[[1]] [[2]]"), strict=True):
        digest = write_workdir(
            root,
            [request("n1", "k", source)],
            [],
            [output("k", text, LAST_START)],
            markers={"n1": 2},
            batches=[batch_line(LAST_START, 1)],
        )
        (root / "runs.jsonl").write_text(
            json.dumps(run_line(LAST_START, digest)),
            encoding="utf-8",
        )
        mark_synthetic(root)
    code, out, manifest, defects = _run(roots, tmp_path)
    assert code is ExitCode.OK
    schema = pq.read_schema(defects)
    assert [(field.name, str(field.type)) for field in schema] == [
        ("workdir", "int64"),
        ("kind", "string"),
        ("context", "string"),
        ("outcome", "string"),
        ("tokens", "int64"),
        ("notes", "int64"),
    ]
    assert all(not field.nullable for field in schema)
    rows = pq.read_table(defects).to_pylist()
    assert [tuple(row.values()) for row in rows] == [
        (0, "marker", "adjacent", "dropped", 1, 1),
        (0, "marker", "adjacent", "kept", 1, 1),
        (0, "number", "small_integer", "kept", 1, 1),
        (1, "marker", "adjacent", "kept", 2, 1),
        (1, "number", "small_integer", "dropped", 1, 1),
    ]
    missing = pq.read_table(out)["missing_markers"].to_pylist()
    assert missing == [1, 0]
    for index, expected in enumerate(missing):
        assert (
            sum(
                row["tokens"]
                for row in rows
                if row["workdir"] == index
                and row["kind"] == "marker"
                and row["outcome"] != "kept"
            )
            == expected
        )
    saved = json.loads(manifest.read_text(encoding="utf-8"))
    assert saved["defects_sha256"] == hashlib.sha256(defects.read_bytes()).hexdigest()
