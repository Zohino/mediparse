"""Proudový zápis soukromých dokladů bez textu zprávy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

import pyarrow as pa

from mediparse.infrastructure.file_digest import file_sha256
from mediparse.infrastructure.parquet_file import write_row_batches

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

    from mediparse.domain.note_slots import MentionEvidence

SCHEMA: Final = pa.schema([
    *(
        pa.field(name, pa.string(), nullable=False)
        for name in ("note_id", "category", "entity_class", "entity", "status")
    ),
    pa.field("cue", pa.string(), nullable=True),
    pa.field("expression", pa.string(), nullable=False),
    *(pa.field(name, pa.int64(), nullable=False) for name in ("mentions", "start")),
])


@dataclass(frozen=True)
class ParquetMentionEvidence:
    """Doklady po dávkách s otiskem zapsané tabulky."""

    path: Path

    def write(self, rows: Iterable[MentionEvidence]) -> str:
        """Zapíše doklady bez držení kohorty v paměti.

        Returns:
            SHA-256 soukromé tabulky.
        """
        write_row_batches(
            self.path,
            (
                row._asdict()
                | {"entity_class": row.entity.entity_class, "entity": row.entity.key}
                for row in rows
            ),
            SCHEMA,
            subject="Doklady extrakce",
        )
        return file_sha256(self.path)
