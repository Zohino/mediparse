"""Zápis veřejné tabulky kvality a nákladů s pevným kontraktem."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Final

import pyarrow as pa

from mediparse.infrastructure.parquet_file import write_rows

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from mediparse.domain.pareto import ParetoRecord

PARETO_SCHEMA: Final = pa.schema([
    pa.field("row_id", pa.string(), nullable=False),
    pa.field("stage", pa.string(), nullable=False),
    pa.field("ablation", pa.string(), nullable=True),
    pa.field("folds", pa.int64(), nullable=False),
    pa.field("macro_f1", pa.float64(), nullable=False),
    pa.field("evaluation_manifest_sha256", pa.string(), nullable=False),
    pa.field("metrics_sha256", pa.string(), nullable=False),
    pa.field("dataset_sha256", pa.string(), nullable=False),
    pa.field("split_sha256", pa.string(), nullable=False),
    pa.field("inference_latency_p50_seconds", pa.float64(), nullable=False),
    pa.field("inference_latency_p95_seconds", pa.float64(), nullable=False),
    pa.field("inference_notes_per_second", pa.float64(), nullable=True),
    pa.field("inference_joules_per_note", pa.float64(), nullable=True),
    pa.field("inference_max_rss_mb", pa.float64(), nullable=True),
    pa.field("inference_gpu_memory_with_model_bytes", pa.float64(), nullable=True),
    pa.field("inference_model_bytes", pa.float64(), nullable=False),
    pa.field("inference_parameters", pa.float64(), nullable=False),
    pa.field("inference_cold_start_seconds", pa.float64(), nullable=False),
    pa.field("inference_machines", pa.string(), nullable=False),
    pa.field("inference_reference_machine", pa.bool_(), nullable=False),
    pa.field("training_seconds", pa.float64(), nullable=False),
    pa.field("training_cpu_seconds", pa.float64(), nullable=True),
    pa.field("training_max_rss_mb", pa.float64(), nullable=True),
    pa.field("training_gpu_hours", pa.float64(), nullable=False),
    pa.field("training_gpu_energy_kwh", pa.float64(), nullable=True),
    pa.field("training_gpu_memory_added_bytes", pa.float64(), nullable=True),
    pa.field("training_machines", pa.string(), nullable=False),
    pa.field("training_energy_kwh", pa.float64(), nullable=True),
    pa.field("training_cost_czk", pa.float64(), nullable=True),
    pa.field("inference_cost_czk_per_note", pa.float64(), nullable=True),
    pa.field("false_negatives_per_note", pa.float64(), nullable=False),
    pa.field("false_positives_per_note", pa.float64(), nullable=False),
    pa.field("czk_per_avoided_mismatch", pa.float64(), nullable=True),
    pa.field("czk_per_avoided_false_negative", pa.float64(), nullable=True),
    pa.field("czk_per_avoided_false_positive", pa.float64(), nullable=True),
    pa.field("operation_matches_training_notes", pa.float64(), nullable=True),
    pa.field("break_even", pa.string(), nullable=True),
    pa.field("break_even_notes", pa.float64(), nullable=True),
    pa.field("cost_model_sha256", pa.string(), nullable=False),
    pa.field("tuning_trials", pa.int64(), nullable=False),
    pa.field("tuning_seconds", pa.float64(), nullable=False),
    pa.field("tuning_machines", pa.string(), nullable=False),
])


@dataclass(frozen=True)
class ParquetParetoTable:
    """Zapisovač jednoho záznamu na řádek matice."""

    path: Path

    def write(self, records: Sequence[ParetoRecord]) -> None:
        """Zapíše záznamy v pořadí vstupů."""
        write_rows(self.path, map(asdict, records), PARETO_SCHEMA)
