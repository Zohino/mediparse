"""Soukromá tabulka porovnání anotací a asertace bez textu zpráv."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import pyarrow as pa

from mediparse.infrastructure.parquet_file import write_rows

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from mediparse.domain.assertion_evaluation import AssessedMention

SCHEMA = pa.schema([
    pa.field("row_id", pa.int64(), nullable=False),
    pa.field("subject_id", pa.int64(), nullable=False),
    pa.field("start", pa.int64(), nullable=False),
    pa.field("end", pa.int64(), nullable=False),
    pa.field("label", pa.string(), nullable=False),
    pa.field("baseline_status", pa.string(), nullable=False),
    pa.field("status", pa.string(), nullable=False),
])


@dataclass(frozen=True)
class ParquetAssessedMentions:
    """Zápis zmínek v pořadí zprávy a pozice."""

    path: Path

    def write(self, mentions: Sequence[AssessedMention]) -> None:
        """Zapíše tabulku se striktním schématem."""
        write_rows(
            self.path,
            (
                {
                    "row_id": mention.note_row_id,
                    "subject_id": mention.subject_id,
                    "start": mention.span.start,
                    "end": mention.span.end,
                    "label": mention.label.value,
                    "baseline_status": mention.baseline.value,
                    "status": mention.status.value,
                }
                for mention in sorted(
                    mentions, key=lambda mention: (mention.note_row_id, *mention.span)
                )
            ),
            SCHEMA,
        )
