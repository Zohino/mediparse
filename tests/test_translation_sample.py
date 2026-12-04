"""Pravidla exportu všech dávek vzorku překladu."""

from __future__ import annotations

import hashlib
import logging
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pyarrow.parquet as pq
import pytest

from mediparse.application.translation_sample import TranslationSampleExport
from mediparse.domain.inputs import InvalidInputError
from mediparse.infrastructure.translation_pilot_workdir import NoteTextTable

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path


def test_existing_texts_refuse_export() -> None:
    """Neprázdný export se odmítne před zápisem."""
    export = Mock()
    export.has_texts.return_value = True
    with pytest.raises(InvalidInputError, match=r"^Výstup vzorku už existuje\.$"):
        TranslationSampleExport(Mock(), export).run()
    export.write.assert_not_called()


def test_export_chains_batches_in_order_and_returns_written_count(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Zapisovač dostane zprávy všech dávek v původním pořadí."""
    caplog.set_level(logging.INFO)
    notes, export = Mock(), Mock()
    notes.batches.return_value = [[("a", "first")], [], [("b", "second")]]
    export.has_texts.return_value = False
    received = []

    def write(rows: Iterable[tuple[str, str]]) -> int:
        received.extend(rows)
        return 7

    export.write.side_effect = write
    assert TranslationSampleExport(notes, export).run() == 7
    assert received == [("a", "first"), ("b", "second")]
    assert caplog.messages == ["Zapsáno 7 zpráv."]


def test_sample_is_written_sorted_by_note_id(tmp_path: Path) -> None:
    """Export řadí dvojice podle ID a odmítne přepsání tabulky."""
    notes = Mock()
    notes.batches.return_value = [[("b", "B"), ("a", "A")]]
    path = tmp_path / "en.parquet"
    sample = TranslationSampleExport(notes, NoteTextTable(path))
    assert sample.run() == 2
    assert pq.read_table(path).to_pydict() == {
        "note_id": ["a", "b"],
        "text": ["A", "B"],
    }
    with pytest.raises(InvalidInputError, match=r"^Výstup vzorku už existuje\.$"):
        sample.run()


def test_pilot_source_digest_is_checked(tmp_path: Path) -> None:
    """Čtení odmítne jiný otisk i prázdný text."""
    table = NoteTextTable(tmp_path / "en.parquet")
    table.write([("a", "A"), ("empty", "")])
    assert table.read("a", hashlib.sha256(b"A").hexdigest()) == "A"
    for note_id, digest in [
        ("a", hashlib.sha256(b"B").hexdigest()),
        ("empty", hashlib.sha256(b"").hexdigest()),
    ]:
        with pytest.raises(
            InvalidInputError, match="Zdrojová zpráva je prázdná nebo má jiný otisk"
        ):
            table.read(note_id, digest)
