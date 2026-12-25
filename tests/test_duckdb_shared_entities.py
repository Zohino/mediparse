"""Oddělení tříd se stejným klíčem při spojování entit zdrojů."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.parquet as pq

from mediparse.domain.assertion import AssertionStatus
from mediparse.domain.extraction_entity import Entity
from mediparse.domain.extraction_scope import EntityClass
from mediparse.domain.note_slots import NoteSlot
from mediparse.domain.text_table_gap import TextCounts
from mediparse.infrastructure.duckdb_reference import SCHEMA
from mediparse.infrastructure.duckdb_shared_entities import DuckDbSharedEntities
from mediparse.infrastructure.note_slots_table import ParquetNoteSlots

if TYPE_CHECKING:
    from pathlib import Path


def test_shared_key_in_different_classes_is_not_shared(tmp_path: Path) -> None:
    """Diagnóza 58 v textu se nespojí s výkonem 58 v referenci."""
    slots = tmp_path / "slots.parquet"
    reference = tmp_path / "reference.parquet"
    entity = Entity(EntityClass.DIAGNOSES, "58")
    ParquetNoteSlots(slots).write([
        NoteSlot(
            "synthetic-note-a",
            "diagnoses",
            entity,
            AssertionStatus.AFFIRMED,
            selected=True,
        )
    ])
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "note_id": "synthetic-note-a",
                    "entity_class": "procedures",
                    "entity": "58",
                }
            ],
            schema=SCHEMA,
        ),
        reference,
    )
    shared = DuckDbSharedEntities(slots, reference).read()
    assert shared.by_category == {}
    assert shared.whole_note == {entity: TextCounts(text=1, both=0)}
