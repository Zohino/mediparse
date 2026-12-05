"""Veřejná tabulka agregátů pilotu překladu bez textů a identifikátorů zpráv."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

import pyarrow as pa

from mediparse.infrastructure.parquet_file import write_arrow

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from pydantic import BaseModel

_NULLABLE_COLUMNS: Final = {
    "kv_cache_tokens",
    "kv_cache_max_concurrency",
    "part_content_ratio_min",
    "part_content_ratio_p1",
    "part_content_ratio_p50",
    "part_content_ratio_p99",
    "part_content_ratio_max",
}

PILOT_SCHEMA: Final = pa.schema([
    pa.field(name, kind, nullable=name in _NULLABLE_COLUMNS)
    for name, kind in (
        ("batch", pa.int64()),
        ("filling", pa.string()),
        ("gpu", pa.string()),
        ("window", pa.int64()),
        ("max_model_len", pa.int64()),
        ("notes", pa.int64()),
        ("parts", pa.int64()),
        ("mid_section_parts", pa.int64()),
        ("prompt_tokens", pa.int64()),
        ("output_tokens", pa.int64()),
        ("truncated_parts", pa.int64()),
        ("empty_parts", pa.int64()),
        ("untranslated_parts", pa.int64()),
        ("notes_truncated", pa.int64()),
        ("notes_untranslated", pa.int64()),
        ("notes_marker_problems", pa.int64()),
        ("missing_markers", pa.int64()),
        ("extra_markers", pa.int64()),
        ("duplicated_markers", pa.int64()),
        ("marker_mismatch_parts", pa.int64()),
        ("notes_marker_mismatch", pa.int64()),
        ("content_outlier_parts", pa.int64()),
        ("notes_content_outlier", pa.int64()),
        ("notes_flagged", pa.int64()),
        ("length_ratio_p5", pa.float64()),
        ("length_ratio_p50", pa.float64()),
        ("length_ratio_p95", pa.float64()),
        ("content_ratio_p5", pa.float64()),
        ("content_ratio_p50", pa.float64()),
        ("content_ratio_p95", pa.float64()),
        ("parts_content_checked", pa.int64()),
        ("part_content_ratio_min", pa.float64()),
        ("part_content_ratio_p1", pa.float64()),
        ("part_content_ratio_p50", pa.float64()),
        ("part_content_ratio_p99", pa.float64()),
        ("part_content_ratio_max", pa.float64()),
        ("content_shift_p1", pa.float64()),
        ("content_shift_p5", pa.float64()),
        ("content_shift_p50", pa.float64()),
        ("content_shift_p95", pa.float64()),
        ("content_shift_p99", pa.float64()),
        ("digits_delta_p1", pa.int64()),
        ("digits_delta_p5", pa.int64()),
        ("digits_delta_p50", pa.int64()),
        ("notes_digits_lost", pa.int64()),
        ("notes_digits_below_first", pa.int64()),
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


DEFECT_SCHEMA: Final = pa.schema([
    pa.field(name, kind, nullable=False)
    for name, kind in (
        ("workdir", pa.int64()),
        ("kind", pa.string()),
        ("context", pa.string()),
        ("outcome", pa.string()),
        ("tokens", pa.int64()),
        ("notes", pa.int64()),
    )
])


@dataclass(frozen=True)
class ParquetTranslationPilotTable:
    """Veřejná tabulka agregátů pilotu překladu."""

    path: Path
    schema: pa.Schema

    def write(self, rows: Sequence[BaseModel]) -> None:
        """Zapíše agregáty pilotu s explicitním veřejným schématem."""
        write_arrow(
            self.path,
            pa.Table.from_pylist(
                [row.model_dump() for row in rows], schema=self.schema
            ),
        )
