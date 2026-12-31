"""Zápis veřejných nákladů extrakce s pevným kontraktem pro R."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Final

import pyarrow as pa

from mediparse.infrastructure.parquet_file import write_rows

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from mediparse.domain.extraction_costs import ExtractionCostRow

EXTRACTION_COSTS_SCHEMA: Final = pa.schema([
    pa.field("method", pa.string(), nullable=False),
    pa.field("device", pa.string(), nullable=False),
    pa.field("latency_p50_seconds", pa.float64(), nullable=False),
    pa.field("latency_p95_seconds", pa.float64(), nullable=False),
    pa.field("notes_per_second", pa.float64(), nullable=True),
    pa.field("joules_per_note", pa.float64(), nullable=True),
    pa.field("cost_czk_per_note", pa.float64(), nullable=True),
    pa.field("costs_sha256", pa.string(), nullable=False),
    pa.field("cost_model_sha256", pa.string(), nullable=False),
])


@dataclass(frozen=True)
class ParquetExtractionCosts:
    """Zapisovač nákladů celých cest extrakce."""

    path: Path

    def write(self, records: Sequence[ExtractionCostRow]) -> None:
        """Zapíše řádky v zadaném pořadí."""
        write_rows(self.path, map(asdict, records), EXTRACTION_COSTS_SCHEMA)
