"""Zápis veřejných agregátů kvality s pevným kontraktem."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Final

import pyarrow as pa

from mediparse.infrastructure.parquet_file import write_rows

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from mediparse.domain.quality import QualityRecord

QUALITY_SCHEMA: Final = pa.schema([
    pa.field("row_id", pa.string(), nullable=False),
    pa.field("baseline_row_id", pa.string(), nullable=True),
    pa.field("metric", pa.string(), nullable=False),
    pa.field("diagnosis", pa.string(), nullable=True),
    pa.field("estimate", pa.float64(), nullable=False),
    pa.field("low", pa.float64(), nullable=False),
    pa.field("high", pa.float64(), nullable=False),
    pa.field("fold_min", pa.float64(), nullable=False),
    pa.field("fold_max", pa.float64(), nullable=False),
    pa.field("evaluation_manifest_sha256", pa.string(), nullable=False),
    pa.field("metrics_sha256", pa.string(), nullable=False),
    pa.field("dataset_sha256", pa.string(), nullable=False),
    pa.field("split_sha256", pa.string(), nullable=False),
])


@dataclass(frozen=True)
class ParquetQualityTable:
    """Zapisovač agregátů kvality modelů."""

    path: Path

    def write(self, records: Sequence[QualityRecord]) -> None:
        """Zapíše záznamy v pořadí vstupů."""
        write_rows(self.path, map(asdict, records), QUALITY_SCHEMA)
