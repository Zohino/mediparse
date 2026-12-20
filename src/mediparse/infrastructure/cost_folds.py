"""Zápis veřejných měření foldů s pevným kontraktem."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Final

import pyarrow as pa

from mediparse.infrastructure.parquet_file import write_rows

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from mediparse.domain.pareto import CostFold

COST_FOLDS_SCHEMA: Final = pa.schema([
    pa.field("row_id", pa.string(), nullable=False),
    pa.field("ablation", pa.string(), nullable=True),
    pa.field("fold", pa.int64(), nullable=False),
    pa.field("device", pa.string(), nullable=False),
    pa.field("evaluation_manifest_sha256", pa.string(), nullable=False),
    pa.field("metrics_sha256", pa.string(), nullable=False),
    pa.field("dataset_sha256", pa.string(), nullable=False),
    pa.field("split_sha256", pa.string(), nullable=False),
    pa.field("inference_latency_p50_seconds", pa.float64(), nullable=False),
    pa.field("inference_latency_p95_seconds", pa.float64(), nullable=False),
    pa.field("inference_notes_per_second", pa.float64(), nullable=True),
    pa.field("inference_joules_per_note", pa.float64(), nullable=True),
    pa.field("inference_cost_czk_per_note", pa.float64(), nullable=True),
    pa.field("inference_cost_czk_per_note_max_cpu_power", pa.float64(), nullable=True),
    pa.field("inference_cost_czk_per_note_min_price", pa.float64(), nullable=True),
    pa.field("inference_cost_czk_per_note_max_price", pa.float64(), nullable=True),
    pa.field("cost_model_sha256", pa.string(), nullable=False),
])


@dataclass(frozen=True)
class ParquetCostFolds:
    """Zapisovač provozních měření jednotlivých foldů."""

    path: Path

    def write(self, records: Sequence[CostFold]) -> None:
        """Zapíše záznamy v pořadí vstupů."""
        write_rows(self.path, map(asdict, records), COST_FOLDS_SCHEMA)
