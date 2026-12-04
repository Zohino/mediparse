"""Export deterministického vzorku, odmítnutí přepisu a stráž reálných dat."""

from __future__ import annotations

import logging
from pathlib import Path
from unittest.mock import Mock

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from mediparse.entrypoints import translation_sample
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.entrypoints.translation_sample import run
from mediparse.infrastructure.translation_pilot_workdir import NoteTextTable
from tests.note_tokens_support import NOTES
from tests.support import mark_synthetic

SAMPLE_NOTES = (*NOTES, ("n5", "38 °C"))


@pytest.fixture
def parquet(tmp_path: Path) -> Path:
    """Zapíše syntetickou tabulku včetně prázdné zprávy.

    Returns:
        Adresář parquetu se značkou syntetiky.
    """
    directory = tmp_path / "tables"
    directory.mkdir()
    mark_synthetic(directory)
    pq.write_table(
        pa.table({
            "note_id": [row[0] for row in SAMPLE_NOTES],
            "text": [row[1] for row in SAMPLE_NOTES],
        }),
        directory / "discharge.parquet",
    )
    return directory


@pytest.mark.parametrize(
    "existing", [False, True], ids=["missing-parents", "empty-directory"]
)
def test_sample_writes_texts_of_sampled_notes(
    parquet: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture, *, existing: bool
) -> None:
    """Export vynechá prázdnou n2 a zachová UTF-8 texty i whitespace."""
    out = tmp_path / "pilot" / "en.parquet"
    if existing:
        out.parent.mkdir(parents=True)
    caplog.set_level(logging.INFO)
    assert (
        run(parquet=parquet, out=out, environ={"CODEX_THREAD_ID": "x"}) == ExitCode.OK
    )
    assert pq.read_table(out).to_pydict() == {
        "note_id": sorted(note_id for note_id, text in SAMPLE_NOTES if text),
        "text": [text for note_id, text in sorted(SAMPLE_NOTES) if text],
    }
    assert "Zapsáno 4 zpráv." in caplog.messages
    assert all(note_id not in caplog.text for note_id, _ in SAMPLE_NOTES)


def test_sample_refuses_nonempty_out(parquet: Path, tmp_path: Path) -> None:
    """Existující export vzorku se nesmí přepsat."""
    out = tmp_path / "en.parquet"
    NoteTextTable(out).write([("x", "původní")])
    assert run(parquet=parquet, out=out, environ={}) == ExitCode.REFUSED
    assert pq.read_table(out).column("text").to_pylist() == ["původní"]


def test_sample_refuses_real_data(parquet: Path, tmp_path: Path) -> None:
    """Neoznačená tabulka v agentovi nevytvoří texty."""
    (parquet / "synthetic.json").unlink()
    out = tmp_path / "en.parquet"
    assert (
        run(parquet=parquet, out=out, environ={"CODEX_THREAD_ID": "x"})
        == ExitCode.REFUSED
    )
    assert not out.exists()


@pytest.mark.parametrize("options", [[], ["--parquet", "P", "--out", "O"]])
def test_main_uses_conventional_paths(
    monkeypatch: pytest.MonkeyPatch, options: list[str]
) -> None:
    """CLI předá defaulty nebo explicitní přesměrování vzorku."""
    monkeypatch.setattr("sys.argv", ["command", *options])
    run = Mock(return_value=ExitCode.OK)
    monkeypatch.setattr(translation_sample, "run", run)
    assert translation_sample.main() is ExitCode.OK
    assert run.call_args.kwargs["parquet"] == Path(
        "P" if options else "resources/mimic/parquet"
    )
    assert run.call_args.kwargs["out"] == Path(
        "O" if options else "resources/mimic/translation/pilot/en.parquet"
    )
