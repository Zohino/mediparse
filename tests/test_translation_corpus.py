"""Kontrakt proudového zdroje a cíle překladu."""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.inputs import InvalidInputError
from mediparse.infrastructure.note_table import SCHEMA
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


def test_cohort_writer_writes_cohort_schema(corpus: ModuleType, tmp_path: Path) -> None:
    """Česká tabulka přenese pacienty a labely v pořadí zápisu."""
    source = tmp_path / "en.parquet"
    write_cohort(
        source, {"n1": "A", "n2": "B"}, labels={"n1": frozenset({Diagnosis.DIABETES})}
    )
    notes = list(corpus.cohort_notes(source))
    target = tmp_path / "nový/cs.parquet"
    with corpus.cohort_writer(target) as write:
        for note, text in zip(notes, ["Česky 1\n", "Česky 2\n"], strict=True):
            write(note, text)
    table = pq.read_table(target)
    assert table.schema.equals(SCHEMA)
    assert table.column("note_id").to_pylist() == ["n1", "n2"]
    assert table.column("language").to_pylist() == ["cs", "cs"]
    assert table.column("text").to_pylist() == ["Česky 1\n", "Česky 2\n"]
    assert table.column("subject_id").to_pylist() == [90000001, 90000001]
    assert table.column("diabetes").to_pylist() == [True, False]
    assert table.column("copd").to_pylist() == [False, False]


def test_cohort_writer_leaves_nothing_on_error(
    corpus: ModuleType, tmp_path: Path
) -> None:
    """Přerušený zápis odstraní i dočasný soubor."""
    path = tmp_path / "cs.parquet"
    source = tmp_path / "en.parquet"
    write_cohort(source, {"n1": "A"})
    note = next(corpus.cohort_notes(source))

    def interrupted_write() -> None:
        """Přeruší zápis po jedné zprávě.

        Raises:
            RuntimeError: Simulované přerušení sběru.
        """
        with corpus.cohort_writer(path) as write:
            write(note, "Česky\n")
            message = "přerušení"
            raise RuntimeError(message)

    with pytest.raises(RuntimeError, match="přerušení"):
        interrupted_write()
    assert not path.exists()
    assert not list(tmp_path.glob("*.tmp"))


def test_cohort_writer_flushes_by_text_size(
    corpus: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Dvanáct znaků dosáhne přesně meze, poslední řádek tvoří druhou skupinu."""
    monkeypatch.setattr(corpus, "BATCH_CHARS", 12)
    source = tmp_path / "en.parquet"
    write_cohort(source, {"n1": "A", "n2": "B", "n3": "C"})
    path = tmp_path / "cs.parquet"
    with corpus.cohort_writer(path) as write:
        for note, text in zip(
            corpus.cohort_notes(source), ["Česky1", "Česky2", "Česky3"], strict=True
        ):
            write(note, text)
    with pq.ParquetFile(path) as result:
        assert result.metadata.num_row_groups == 2
        table = result.read()
        assert table.column("note_id").to_pylist() == ["n1", "n2", "n3"]
        assert table.column("text").to_pylist() == [
            "Česky1",
            "Česky2",
            "Česky3",
        ]
