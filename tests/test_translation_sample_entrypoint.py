"""Export deterministického vzorku, odmítnutí přepisu a stráž reálných dat."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from mediparse.entrypoints.exit_code import ExitCode
from mediparse.entrypoints.translation_sample import run
from tests.note_tokens_support import NOTES
from tests.support import mark_synthetic

if TYPE_CHECKING:
    from pathlib import Path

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
    out = tmp_path / "pilot" / "en"
    if existing:
        out.mkdir(parents=True)
    caplog.set_level(logging.INFO)
    assert (
        run(parquet=parquet, out=out, environ={"CODEX_THREAD_ID": "x"}) == ExitCode.OK
    )
    assert {path.name: path.read_bytes() for path in out.glob("*.txt")} == {
        f"{note_id}.txt": text.encode("utf-8") for note_id, text in SAMPLE_NOTES if text
    }
    assert "Zapsáno 4 zpráv." in caplog.messages
    assert all(note_id not in caplog.text for note_id, _ in SAMPLE_NOTES)


def test_sample_refuses_nonempty_out(parquet: Path, tmp_path: Path) -> None:
    """Existující textový export se nesmí přepsat."""
    out = tmp_path / "en"
    out.mkdir()
    (out / "x.txt").write_text("původní", encoding="utf-8")
    assert run(parquet=parquet, out=out, environ={}) == ExitCode.REFUSED
    assert (out / "x.txt").read_text(encoding="utf-8") == "původní"


def test_sample_refuses_real_data(parquet: Path, tmp_path: Path) -> None:
    """Neoznačená tabulka v agentovi nevytvoří texty."""
    (parquet / "synthetic.json").unlink()
    out = tmp_path / "en"
    assert (
        run(parquet=parquet, out=out, environ={"CODEX_THREAD_ID": "x"})
        == ExitCode.REFUSED
    )
    assert not any(out.glob("*.txt"))
