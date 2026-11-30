"""Veřejná tabulka pilotu, provenance a stráž přístupu k pracovním souborům."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from unittest.mock import Mock

import pyarrow.parquet as pq
import pytest

from mediparse.domain.environment import SourceRevision
from mediparse.entrypoints import translation_pilot
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.entrypoints.translation_pilot import run
from tests.support import mark_synthetic, missing_revision
from tests.workdir_support import (
    LAST_START,
    batch_line,
    request,
    run_line,
    write_workdir,
)


@pytest.fixture
def workdirs(tmp_path: Path) -> list[Path]:
    """Dvě dávky stejného plánu, označené jako syntetika.

    Returns:
        Adresáře b25 a b256.
    """
    roots = [tmp_path / "b25", tmp_path / "b256"]
    for root, batch in zip(roots, (25, 256), strict=True):
        digest = write_workdir(
            root,
            [request("n1", "k", "syntetika")],
            [],
            [],
            batches=[batch_line(LAST_START, 1)],
        )
        (root / "runs.jsonl").write_text(
            json.dumps(run_line(LAST_START, digest, batch=batch)), encoding="utf-8"
        )
        mark_synthetic(root)
    return roots


def test_pilot_writes_one_row_per_workdir_and_manifest(
    workdirs: list[Path], tmp_path: Path
) -> None:
    """Schéma je veřejné, hashe pocházejí z bajtů a manifest nese oba běhy."""
    out, manifest = tmp_path / "pilot.parquet", tmp_path / "manifest.json"
    assert (
        run(
            workdirs=workdirs,
            out=out,
            manifest=manifest,
            environ={"CODEX_THREAD_ID": "x"},
            revision=lambda: SourceRevision(commit="c" * 40, dirty=False),
        )
        == ExitCode.OK
    )
    assert pq.read_schema(out).names == [
        "batch",
        "gpu",
        "notes",
        "parts",
        "prompt_tokens",
        "output_tokens",
        "truncated_parts",
        "load_seconds",
        "translate_seconds",
        "memory_used_gb",
        "kv_cache_tokens",
        "kv_cache_max_concurrency",
        "max_num_seqs",
        "max_num_batched_tokens",
        "parts_per_note_p50",
        "parts_per_note_p95",
        "parts_per_note_max",
    ]
    assert pq.read_table(out)["batch"].to_pylist() == [25, 256]
    assert [field.name for field in pq.read_schema(out) if field.nullable] == [
        "kv_cache_tokens",
        "kv_cache_max_concurrency",
    ]
    assert out.read_bytes() != (workdirs[0] / "requests.json").read_bytes()
    saved = json.loads(manifest.read_text(encoding="utf-8"))
    assert saved["results_sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()
    assert (
        saved["requests_sha256"]
        == hashlib.sha256((workdirs[0] / "requests.json").read_bytes()).hexdigest()
    )
    assert len(saved["translation_runs"]) == 2


@pytest.mark.parametrize("reason", ["invalid", "real"])
def test_pilot_refuses_invalid_workdir_or_real_data(
    workdirs: list[Path], tmp_path: Path, reason: str
) -> None:
    """Chybná provenance i neoznačená data skončí před zápisem výstupů."""
    root = workdirs[0]
    if reason == "invalid":
        (root / "runs.jsonl").write_text(
            json.dumps(run_line(LAST_START, "f" * 64)), encoding="utf-8"
        )
    else:
        (root / "synthetic.json").unlink()
    out, manifest = tmp_path / "pilot.parquet", tmp_path / "manifest.json"
    assert (
        run(
            workdirs=workdirs,
            out=out,
            manifest=manifest,
            environ={"CODEX_THREAD_ID": "x"},
            revision=lambda: SourceRevision(commit="c" * 40, dirty=False),
        )
        == ExitCode.REFUSED
    )
    assert not out.exists()
    assert not manifest.exists()


@pytest.mark.parametrize("options", [[], ["--results", "R"]])
def test_main_uses_conventional_outputs(
    monkeypatch: pytest.MonkeyPatch, options: list[str]
) -> None:
    """CLI přijme dva poziční adresáře a odvodí výstupy pilotu."""
    monkeypatch.setattr("sys.argv", ["command", "a", "b", *options])
    run = Mock(return_value=ExitCode.OK)
    monkeypatch.setattr(translation_pilot, "run", run)
    assert translation_pilot.main() is ExitCode.OK
    assert run.call_args.kwargs["workdirs"] == [Path("a"), Path("b")]
    root = "R" if options else "results"
    assert run.call_args.kwargs["out"] == Path(
        root + "/pilot/translation_pilot.parquet"
    )
    assert run.call_args.kwargs["manifest"] == Path(
        root + "/pilot/translation_pilot_manifest.json"
    )


def test_unreadable_revision_is_refused_before_table(
    workdirs: list[Path], tmp_path: Path
) -> None:
    """Nečitelná revize odmítne pilot před zápisem veřejné tabulky i manifestu."""
    out, manifest = tmp_path / "pilot.parquet", tmp_path / "manifest.json"
    assert (
        run(
            workdirs=workdirs,
            out=out,
            manifest=manifest,
            environ={"CODEX_THREAD_ID": "test"},
            revision=missing_revision,
        )
        is ExitCode.REFUSED
    )
    assert not out.exists()
    assert not manifest.exists()
