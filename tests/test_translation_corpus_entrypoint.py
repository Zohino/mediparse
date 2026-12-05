"""Veřejná provenance korpusu a odmítnutí neúplných nebo chráněných vstupů."""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING

import pytest

from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.note import note_id
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.entrypoints.translation_corpus import run
from mediparse.infrastructure.collected_translation_workdir import (
    CollectedTranslationWorkdir,
)
from tests.support import fixed_revision, mark_synthetic
from tests.workdir_support import (
    LAST_START,
    batch_line,
    output,
    request,
    run_line,
    write_cohort,
    write_workdir,
)

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def corpus_files(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    """Dva shardy, tři originály, dvě české zprávy a jedna v karanténě.

    Returns:
        Pracovní adresář, zdroj, korpus a veřejný výstup.
    """
    root = tmp_path / "work"
    ids = [note_id(90000001, k) for k in (1, 2, 3)]
    write_workdir(root, [request(n, n, "en") for n in ids], [], [], batches=[])
    (root / "outputs.jsonl").unlink()
    (root / "runs.jsonl").unlink()
    (root / "batches.jsonl").unlink()
    for i, group in enumerate((ids[:2], ids[2:])):
        (root / f"outputs.{i}-of-2.jsonl").write_text(
            "".join(json.dumps(output(n, "cs", LAST_START)) + "\n" for n in group),
            encoding="utf-8",
        )
        (root / f"runs.{i}-of-2.jsonl").write_text(
            json.dumps(run_line(LAST_START, "0" * 64, loaded_seconds=180.0)),
            encoding="utf-8",
        )
        (root / f"batches.{i}-of-2.jsonl").write_text(
            json.dumps(batch_line(LAST_START, len(group), 1620.0)), encoding="utf-8"
        )
    quarantine = root / "quarantine"
    quarantine.mkdir()
    (quarantine / "defects.json").write_text(
        json.dumps({ids[1]: {"Uříznutý překlad": ["část"]}}), encoding="utf-8"
    )
    source, target = tmp_path / "source/en.parquet", tmp_path / "target/cs.parquet"
    write_cohort(source, dict.fromkeys(ids, "en"))
    write_cohort(target, dict.fromkeys((ids[0], ids[2]), "cs\n"), language="cs")
    return root, source, target, tmp_path / "cohort.json"


@pytest.mark.parametrize(
    ("agent", "synthetic", "expected"),
    [
        (False, False, ExitCode.OK),
        (True, False, ExitCode.REFUSED),
        (True, True, ExitCode.OK),
    ],
)
def test_corpus_manifest_and_access_guard(
    corpus_files: tuple[Path, Path, Path, Path],
    *,
    agent: bool,
    synthetic: bool,
    expected: ExitCode,
) -> None:
    """Stráž odmítne neoznačené vstupy agenta, veřejný výstup nese skutečné otisky."""
    root, source, target, out = corpus_files
    if synthetic:
        for path in (root, source.parent, target.parent):
            mark_synthetic(path)
    code = run(
        workdir=root,
        source=source,
        target=target,
        out=out,
        environ={"CODEX_THREAD_ID": "x"} if agent else {},
        revision=fixed_revision,
    )
    assert code is expected
    if expected is ExitCode.REFUSED:
        assert not out.exists()
        return
    manifest = json.loads(out.read_text(encoding="utf-8"))
    assert manifest["summary"] == {
        "notes": 3,
        "translated_notes": 2,
        "quarantined_notes": 1,
        "quarantine_rate": pytest.approx(1 / 3),
        "quarantined_by_defect": {"Uříznutý překlad": 1},
        "corpus_parts": 2,
        "marker_mismatch_parts": 0,
        "marker_mismatch_rate": 0.0,
        "load_gpu_hours": pytest.approx(0.1),
        "translate_gpu_hours": pytest.approx(0.9),
        "gpu_hours": pytest.approx(1.0),
        "prompt_tokens": 20,
        "output_tokens": 40,
    }
    for field, path in (
        ("source_sha256", source),
        ("corpus_sha256", target),
        ("requests_sha256", root / "requests.jsonl"),
    ):
        assert manifest[field] == hashlib.sha256(path.read_bytes()).hexdigest()
    listing = "".join(
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n"
        for path in sorted(root.glob("outputs.*.jsonl"))
    )
    assert manifest["outputs_sha256"] == hashlib.sha256(listing.encode()).hexdigest()
    assert len(manifest["translation_runs"]) == 2
    assert manifest["environment"]["source"] == fixed_revision().model_dump(mode="json")


@pytest.mark.parametrize("unmarked", ["workdir", "source", "target"])
def test_access_guard_refuses_each_unmarked_input(
    corpus_files: tuple[Path, Path, Path, Path], unmarked: str
) -> None:
    """Každý vstup samostatně vyžaduje značku syntetiky v prostředí agenta."""
    root, source, target, out = corpus_files
    for name, path in (
        ("workdir", root),
        ("source", source.parent),
        ("target", target.parent),
    ):
        if name != unmarked:
            mark_synthetic(path)
    assert (
        run(
            workdir=root,
            source=source,
            target=target,
            out=out,
            environ={"CODEX_THREAD_ID": "x"},
            revision=fixed_revision,
        )
        is ExitCode.REFUSED
    )
    assert not out.exists()


def test_incomplete_corpus_is_refused_without_output(
    corpus_files: tuple[Path, Path, Path, Path],
) -> None:
    """Chybějící zpráva zabrání zápisu veřejné provenance."""
    root, source, target, out = corpus_files
    write_cohort(target, {note_id(90000001, 1): "cs\n"}, language="cs")
    assert (
        run(
            workdir=root,
            source=source,
            target=target,
            out=out,
            environ={},
            revision=fixed_revision,
        )
        is ExitCode.REFUSED
    )
    assert not out.exists()


@pytest.mark.parametrize("content", [None, '{"private-note": 1}'])
def test_quarantine_refuses_missing_or_invalid_without_note_id(
    tmp_path: Path, content: str | None
) -> None:
    """Neplatná karanténa neprozradí klíč slovníku v chybě pydanticu."""
    quarantine = tmp_path / "quarantine"
    quarantine.mkdir()
    if content is not None:
        (quarantine / "defects.json").write_text(content, encoding="utf-8")
    with pytest.raises(InvalidInputError, match=r"defects\.json") as error:
        CollectedTranslationWorkdir(tmp_path).quarantine()
    assert "private" not in str(error.value)
