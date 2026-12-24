"""Proudová soukromá tabulka úseků označených modelem."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import batched
from typing import TYPE_CHECKING

import pyarrow as pa

from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.mention_span import MentionSpan
from mediparse.domain.model_mentions import MentionType, ModelMention, NoteMentions
from mediparse.infrastructure.parquet_file import iter_batches, write_batches

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator
    from pathlib import Path

SCHEMA = pa.schema([
    pa.field("note_id", pa.string(), nullable=False),
    *(
        pa.field(
            name, pa.list_(pa.field("item", dtype, nullable=False)), nullable=False
        )
        for name, dtype in (
            ("starts", pa.int32()),
            ("ends", pa.int32()),
            ("types", pa.string()),
        )
    ),
])


@dataclass(frozen=True)
class ParquetNoteMentions:
    """Zápis i čtení všech zpráv bez NULL a bez ztráty pořadí."""

    path: Path

    def write(self, mentions: Iterable[NoteMentions]) -> None:
        """Zapíše omezené dávky nálezů.

        Raises:
            InvalidInputError: Tabulku nelze zapsat.
        """
        try:
            write_batches(self.path, _batches(mentions), SCHEMA)
        except (OSError, pa.ArrowException):
            msg = "Tabulku nálezů nelze zapsat."
            raise InvalidInputError(msg) from None

    def read(self) -> Iterator[NoteMentions]:
        """Načte záznamy se schématem a shodnou délkou seznamů.

        Yields:
            Zprávy v pořadí souboru.

        Raises:
            InvalidInputError: Hodnoty tabulky nejsou platnými nálezy.
        """
        try:
            for batch in iter_batches(self.path, SCHEMA, batch_size=2000):
                for row in batch.to_pylist():
                    yield _note(row)
        except InvalidInputError:
            raise
        except (TypeError, ValueError, OSError, pa.ArrowException):
            msg = "Tabulka nálezů obsahuje neplatné hodnoty."
            raise InvalidInputError(msg) from None


def _note(row: dict) -> NoteMentions:
    if row["note_id"] is None or any(
        row[key] is None or any(value is None for value in row[key])
        for key in ("starts", "ends", "types")
    ):
        msg = "Tabulka nálezů obsahuje NULL."
        raise InvalidInputError(msg)
    return NoteMentions(
        row["note_id"],
        tuple(
            ModelMention(MentionSpan(start, end), MentionType(kind))
            for start, end, kind in zip(
                row["starts"], row["ends"], row["types"], strict=True
            )
        ),
    )


def _batches(mentions: Iterable[NoteMentions]) -> Iterator[pa.RecordBatch]:
    for batch in batched(mentions, 2000, strict=False):
        yield pa.RecordBatch.from_pylist(
            [
                {
                    "note_id": note.note_id,
                    "starts": [mention.span.start for mention in note.mentions],
                    "ends": [mention.span.end for mention in note.mentions],
                    "types": [mention.mention_type.value for mention in note.mentions],
                }
                for note in batch
            ],
            schema=SCHEMA,
        )
