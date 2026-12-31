"""Proudový zápis soukromé tabulky entit zpráv."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import pyarrow as pa

from mediparse.infrastructure.parquet_file import write_row_batches

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

    from mediparse.domain.note_slots import NoteSlot

SCHEMA = pa.schema([
    *(
        pa.field(name, pa.string(), nullable=False)
        for name in ("note_id", "category", "entity_class", "entity", "status")
    ),
    pa.field("selected", pa.bool_(), nullable=False),
])


@dataclass(frozen=True)
class ParquetNoteSlots:
    """Zápis omezených dávek bez držení celé tabulky."""

    path: Path

    def write(self, slots: Iterable[NoteSlot]) -> None:
        """Zapíše i prázdný proud a skryje hodnoty při chybě konverze.

        Raises:
            InvalidInputError: Výstup nelze zapsat.
        """
        write_row_batches(
            self.path, (_row(slot) for slot in slots), SCHEMA, subject="Tabulku entit"
        )


def _row(slot: NoteSlot) -> dict[str, object]:
    return {
        "note_id": slot.note_id,
        "category": slot.category,
        "entity_class": slot.entity.entity_class.value,
        "entity": slot.entity.key,
        "status": slot.status.value,
        "selected": slot.selected,
    }
