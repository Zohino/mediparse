"""Zápis veřejných cen dvojic modelů s pevným kontraktem."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Final

import pyarrow as pa

from mediparse.infrastructure.parquet_file import write_rows

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from mediparse.domain.pareto import CostComparison

COST_COMPARISONS_SCHEMA: Final = pa.schema([
    pa.field("row_id", pa.string(), nullable=False),
    pa.field("baseline_row_id", pa.string(), nullable=False),
    pa.field("inference_cost_czk_per_note_difference", pa.float64(), nullable=True),
    pa.field("czk_per_avoided_mismatch", pa.float64(), nullable=True),
    pa.field("czk_per_avoided_false_negative", pa.float64(), nullable=True),
    pa.field("czk_per_avoided_false_positive", pa.float64(), nullable=True),
    pa.field("evaluation_manifest_sha256", pa.string(), nullable=False),
    pa.field("metrics_sha256", pa.string(), nullable=False),
    pa.field("baseline_evaluation_manifest_sha256", pa.string(), nullable=False),
    pa.field("baseline_metrics_sha256", pa.string(), nullable=False),
    pa.field("dataset_sha256", pa.string(), nullable=False),
    pa.field("split_sha256", pa.string(), nullable=False),
    pa.field("cost_model_sha256", pa.string(), nullable=False),
])


@dataclass(frozen=True)
class ParquetCostComparisons:
    """Zapisovač cen všech dvojic modelů."""

    path: Path

    def write(self, records: Sequence[CostComparison]) -> None:
        """Zapíše záznamy v pořadí vstupů."""
        write_rows(self.path, map(asdict, records), COST_COMPARISONS_SCHEMA)
