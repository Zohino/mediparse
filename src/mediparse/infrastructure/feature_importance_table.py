"""Veřejná tabulka nejvlivnějších příznaků s pevným kontraktem."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Final

import pyarrow as pa

from mediparse.infrastructure.parquet_file import write_rows

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from mediparse.domain.feature_importance import FeatureImportanceRecord

FEATURE_IMPORTANCE_SCHEMA: Final = pa.schema([
    pa.field("row_id", pa.string(), nullable=False),
    pa.field("diagnosis", pa.string(), nullable=False),
    pa.field("rank", pa.int64(), nullable=False),
    pa.field("feature", pa.string(), nullable=False),
    pa.field("influence", pa.float64(), nullable=False),
    pa.field("influence_min", pa.float64(), nullable=False),
    pa.field("influence_max", pa.float64(), nullable=False),
    pa.field("weight", pa.float64(), nullable=False),
    pa.field("weight_min", pa.float64(), nullable=False),
    pa.field("weight_max", pa.float64(), nullable=False),
    pa.field("notes", pa.int64(), nullable=False),
    pa.field("evaluated_notes", pa.int64(), nullable=False),
    pa.field("evaluation_manifest_sha256", pa.string(), nullable=False),
    pa.field("metrics_sha256", pa.string(), nullable=False),
    pa.field("dataset_sha256", pa.string(), nullable=False),
    pa.field("split_sha256", pa.string(), nullable=False),
])


@dataclass(frozen=True)
class ParquetFeatureImportanceTable:
    """Zapisovač pořadí příznaků bez řádkových dat."""

    path: Path

    def write(self, records: Sequence[FeatureImportanceRecord]) -> None:
        """Rozloží vnořený příznak a zapíše záznamy."""
        rows = []
        for record in records:
            row = asdict(record)
            row.update(row.pop("ranked"))
            rows.append(row)
        write_rows(self.path, rows, FEATURE_IMPORTANCE_SCHEMA)
