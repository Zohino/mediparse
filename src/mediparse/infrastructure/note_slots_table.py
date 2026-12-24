"""Proudový zápis soukromé tabulky entit zpráv."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import batched
from typing import TYPE_CHECKING

import pyarrow as pa

from mediparse.domain.inputs import InvalidInputError
from mediparse.infrastructure.parquet_file import write_batches

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator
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
        try:
            write_batches(self.path, _batches(slots), SCHEMA)
        except (OSError, pa.ArrowException) as error:
            msg = f"Tabulku entit nelze zapsat: {type(error).__name__}."
            raise InvalidInputError(msg) from None


def _batches(slots: Iterable[NoteSlot]) -> Iterator[pa.RecordBatch]:
    for batch in batched(slots, 2000, strict=False):
        yield pa.RecordBatch.from_pylist(
            [
                {
                    "note_id": slot.note_id,
                    "category": slot.category,
                    "entity_class": slot.entity.entity_class.value,
                    "entity": slot.entity.key,
                    "status": slot.status.value,
                    "selected": slot.selected,
                }
                for slot in batch
            ],
            schema=SCHEMA,
        )
