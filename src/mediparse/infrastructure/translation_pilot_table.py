"""Veřejná tabulka agregátů pilotu překladu bez textů a identifikátorů zpráv."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

import pyarrow as pa

from mediparse.infrastructure.parquet_file import write_arrow

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from mediparse.domain.translation_pilot import TranslationPilotRow

PILOT_SCHEMA: Final = pa.schema([
    pa.field(
        name, kind, nullable=name in {"kv_cache_tokens", "kv_cache_max_concurrency"}
    )
    for name, kind in (
        ("batch", pa.int64()),
        ("gpu", pa.string()),
        ("notes", pa.int64()),
        ("parts", pa.int64()),
        ("prompt_tokens", pa.int64()),
        ("output_tokens", pa.int64()),
        ("truncated_parts", pa.int64()),
        ("load_seconds", pa.float64()),
        ("translate_seconds", pa.float64()),
        ("memory_used_gb", pa.float64()),
        ("kv_cache_tokens", pa.int64()),
        ("kv_cache_max_concurrency", pa.float64()),
        ("max_num_seqs", pa.int64()),
        ("max_num_batched_tokens", pa.int64()),
        ("parts_per_note_p50", pa.int64()),
        ("parts_per_note_p95", pa.int64()),
        ("parts_per_note_max", pa.int64()),
    )
])


@dataclass(frozen=True)
class ParquetTranslationPilotTable:
    """Veřejná tabulka agregátů pilotu překladu."""

    path: Path

    def write(self, rows: Sequence[TranslationPilotRow]) -> None:
        """Zapíše agregáty pilotu s explicitním veřejným schématem."""
        write_arrow(
            self.path,
            pa.Table.from_pylist(
                [row.model_dump() for row in rows], schema=PILOT_SCHEMA
            ),
        )
