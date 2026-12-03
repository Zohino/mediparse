"""Export celé kohorty se zachováním bajtů a stráží přístupu."""

from __future__ import annotations

import logging
from pathlib import Path
from unittest.mock import Mock

import pytest

from mediparse.domain.input_note import InputNote
from mediparse.domain.language import Language
from mediparse.entrypoints import translation_cohort
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.infrastructure.note_table import ParquetNoteTable
from tests.support import mark_synthetic


@pytest.fixture
def cohort(tmp_path: Path) -> Path:
    """Zapíše tři syntetické zprávy v kontraktu kohorty.

    Returns:
        Cesta označeného parquetu.
    """
    path = tmp_path / "cohort" / "cohort.parquet"
    ParquetNoteTable(path).write([
        InputNote("90000001-DS-1", 90000001, Language.EN, "Hb 7.2 g/dL\n", frozenset()),
        InputNote(
            "90000001-DS-2", 90000001, Language.EN, "  °C  ±\r\n\nend", frozenset()
        ),
        InputNote("90000001-DS-3", 90000001, Language.EN, "x", frozenset()),
    ])
    mark_synthetic(path.parent)
    return path


def test_cohort_writes_every_note_byte_exact(
    cohort: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Všechny zprávy zachovají přesné UTF-8 bajty včetně whitespace."""
    out = tmp_path / "translation" / "cohort" / "en"
    caplog.set_level(logging.INFO)
    assert (
        translation_cohort.run(cohort=cohort, out=out, environ={"CODEX_THREAD_ID": "x"})
        == ExitCode.OK
    )
    assert {p.name: p.read_bytes() for p in out.iterdir()} == {
        "90000001-DS-1.txt": b"Hb 7.2 g/dL\n",
        "90000001-DS-2.txt": "  °C  ±\r\n\nend".encode(),
        "90000001-DS-3.txt": b"x",
    }
    assert caplog.messages == ["Zapsáno 3 zpráv."]


@pytest.mark.parametrize("entry", ["x.txt", "marker.json"])
def test_cohort_refuses_nonempty_out(cohort: Path, tmp_path: Path, entry: str) -> None:
    """Jakákoli položka v cíli zabrání exportu a zůstane beze změny."""
    out = tmp_path / "translation" / "cohort" / "en"
    out.mkdir(parents=True)
    (out / entry).write_text("původní", encoding="utf-8")
    assert (
        translation_cohort.run(cohort=cohort, out=out, environ={}) == ExitCode.REFUSED
    )
    assert [p.name for p in out.iterdir()] == [entry]
    assert (out / entry).read_text(encoding="utf-8") == "původní"
    assert not any(p.name.startswith(".en-") for p in out.parent.iterdir())


def test_cohort_refuses_real_data(cohort: Path, tmp_path: Path) -> None:
    """Stráž odmítne neoznačená data před vytvořením cíle."""
    (cohort.parent / "synthetic.json").unlink()
    out = tmp_path / "en"
    assert (
        translation_cohort.run(cohort=cohort, out=out, environ={"CODEX_THREAD_ID": "x"})
        == ExitCode.REFUSED
    )
    assert not out.exists()


@pytest.mark.parametrize("options", [[], ["--cohort", "C", "--out", "O"]])
def test_main_uses_conventional_paths(
    monkeypatch: pytest.MonkeyPatch, options: list[str]
) -> None:
    """CLI předá konvenční nebo explicitní cesty."""
    monkeypatch.setattr("sys.argv", ["command", *options])
    run = Mock(return_value=ExitCode.OK)
    monkeypatch.setattr(translation_cohort, "run", run)
    assert translation_cohort.main() is ExitCode.OK
    assert run.call_args.kwargs["cohort"] == Path(
        "C" if options else "resources/mimic/cohort.parquet"
    )
    assert run.call_args.kwargs["out"] == Path(
        "O" if options else "resources/mimic/translation/cohort/en"
    )
