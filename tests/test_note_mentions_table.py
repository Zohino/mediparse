"""Proudový kontrakt nálezů modelu včetně nulových zpráv."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path


import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.mention_span import MentionSpan
from mediparse.domain.model_mentions import MentionType, ModelMention, NoteMentions
from mediparse.infrastructure.note_mentions_table import ParquetNoteMentions


def test_mentions_roundtrip(tmp_path: Path) -> None:
    """Zápis zachová typy, úseky i zprávu bez nálezu."""
    notes = [
        NoteMentions(
            "synthetic-note-a", (ModelMention(MentionSpan(0, 4), MentionType.PROBLEM),)
        ),
        NoteMentions("synthetic-note-b", ()),
    ]
    table = ParquetNoteMentions(tmp_path / "mentions.parquet")
    table.write(iter(notes))
    assert list(table.read()) == notes


def test_other_schema_refused(tmp_path: Path) -> None:
    """Jiná tabulka se nesmí interpretovat jako nálezy."""
    path = tmp_path / "other.parquet"
    pq.write_table(pa.table({"note_id": ["synthetic-note-a"]}), path)
    with pytest.raises(InvalidInputError, match="schématu"):
        list(ParquetNoteMentions(path).read())


def test_failed_write_masks_cell(tmp_path: Path) -> None:
    """Neplatné UTF-8 neprozradí hodnotu buňky ani původní příčinu."""
    with pytest.raises(InvalidInputError) as caught:
        ParquetNoteMentions(tmp_path / "mentions.parquet").write([
            NoteMentions("synthetic\ud800", ())
        ])
    assert str(caught.value) == "Tabulku nálezů nelze zapsat: UnicodeEncodeError."
    assert caught.value.__cause__ is None
    assert caught.value.__suppress_context__ is True
