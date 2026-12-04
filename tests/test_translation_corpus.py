"""Kontrakt proudového zdroje a cíle překladu."""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.inputs import InvalidInputError
from tests.support import REPOSITORY, load_script
from tests.workdir_support import write_cohort

if TYPE_CHECKING:
    from pathlib import Path
    from types import ModuleType


@pytest.fixture
def corpus(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Načte skript korpusu.

    Returns:
        Modul překladového korpusu.
    """
    return load_script(REPOSITORY / "translation/corpus.py", monkeypatch)


def test_source_digest_matches_former_file_bytes(
    corpus: ModuleType, tmp_path: Path
) -> None:
    """BOM a CRLF mají stejný otisk jako původní soubor."""
    path = tmp_path / "en.parquet"
    write_cohort(path, {"n1": "\ufeffA ___\r\nB\n"})
    expected = hashlib.sha256(b"\xef\xbb\xbfA ___\r\nB\n").hexdigest()
    assert next(corpus.cohort_notes(path)).sha256 == expected
    assert next(corpus.source_texts(path)).sha256 == expected


def test_cohort_note_carries_transfer_columns(
    corpus: ModuleType, tmp_path: Path
) -> None:
    """Přenášejí se jen pacient a labely."""
    path = tmp_path / "en.parquet"
    write_cohort(path, {"n1": "A"}, labels={"n1": frozenset({Diagnosis.DIABETES})})
    note = next(corpus.cohort_notes(path))
    assert note.row["subject_id"] == 90000001
    assert note.row["diabetes"] is True
    assert note.row["copd"] is False
    assert not {"note_id", "text", "language"} & note.row.keys()


@pytest.mark.parametrize("reader", ["source_texts", "cohort_notes"])
@pytest.mark.parametrize("order", [["n2", "n1"], ["n1", "n1"]])
def test_unsorted_or_duplicated_source_is_refused(
    corpus: ModuleType, tmp_path: Path, reader: str, order: list[str]
) -> None:
    """Neplatné pořadí nesmí zveřejnit identifikátor ve výjimce."""
    path = tmp_path / "en.parquet"
    write_cohort(path, {"n1": "A", "n2": "B"})
    table = pq.read_table(path).set_column(
        0, pa.field("note_id", pa.string(), nullable=False), pa.array(order)
    )
    pq.write_table(table, path)
    with pytest.raises(
        InvalidInputError, match=r"^Zdroj není seřazený podle note_id bez opakování\.$"
    ) as error:
        list(getattr(corpus, reader)(path))
    assert "n1" not in str(error.value)


def test_czech_cohort_row_is_refused(corpus: ModuleType, tmp_path: Path) -> None:
    """Sběr přijímá pouze anglický zdroj."""
    path = tmp_path / "en.parquet"
    write_cohort(path, {"n1": "A"}, language="cs")
    with pytest.raises(
        InvalidInputError, match=r"^Zdroj obsahuje řádek, který není v angličtině\.$"
    ):
        list(corpus.cohort_notes(path))
