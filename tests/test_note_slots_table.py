"""Ochrana hodnot buněk při chybě zápisu tabulky entit."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from mediparse.domain.assertion import AssertionStatus
from mediparse.domain.extraction_entity import Entity
from mediparse.domain.extraction_scope import EntityClass
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.note_slots import NoteSlot
from mediparse.infrastructure.note_slots_table import ParquetNoteSlots

if TYPE_CHECKING:
    from pathlib import Path


def test_failed_write_masks_cell(tmp_path: Path) -> None:
    """Chyba převodu neprozradí hodnotu buňky ani původní příčinu."""
    slot = NoteSlot(
        "synthetic-note-a",
        "diagnoses",
        Entity(EntityClass.DIAGNOSES, "copd"),
        AssertionStatus.AFFIRMED,
        # Neplatný typ vynutí chybu ArrowInvalid obsahující hodnotu buňky.
        "synthetic-note-a",  # ty: ignore[invalid-argument-type]
    )
    with pytest.raises(InvalidInputError) as caught:
        ParquetNoteSlots(tmp_path / "slots.parquet").write([slot])
    assert str(caught.value) == "Tabulku entit nelze zapsat: ArrowInvalid."
    assert caught.value.__cause__ is None
