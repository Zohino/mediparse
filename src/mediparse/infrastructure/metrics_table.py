"""Metriky evaluace v jednom souboru parquet s pevným schématem."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

import pyarrow as pa

from mediparse.domain.evaluation import DecisionMetrics, DiagnosisMetrics, FoldSpread
from mediparse.infrastructure.parquet_file import (
    parse_diagnosis,
    read_table,
    write_table,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from mediparse.domain.run_table import RunRecord

_METRIC_FIELDS: Final = (
    pa.field("precision", pa.float64(), nullable=False),
    pa.field("recall", pa.float64(), nullable=False),
    pa.field("f1", pa.float64(), nullable=False),
    pa.field("accuracy", pa.float64(), nullable=False),
    pa.field("roc_auc_mean", pa.float64(), nullable=False),
    pa.field("roc_auc_sd", pa.float64(), nullable=False),
    pa.field("pr_auc_mean", pa.float64(), nullable=False),
    pa.field("pr_auc_sd", pa.float64(), nullable=False),
)

SCHEMA: Final = pa.schema([
    pa.field("row_id", pa.string(), nullable=False),
    pa.field("diagnosis", pa.string(), nullable=False),
    pa.field("test_notes", pa.int64(), nullable=False),
    pa.field("test_positives", pa.int64(), nullable=False),
    *_METRIC_FIELDS,
])


def _metric_columns(metrics: Sequence[DiagnosisMetrics]) -> dict[str, Any]:
    """Převede binární metriky na sloupce tabulky evaluace.

    Returns:
        Osm metrik ve stejném pořadí jako _METRIC_FIELDS, řádky v pořadí vstupu.
    """
    return {
        "row_id": [item.row_id for item in metrics],
        "diagnosis": [item.diagnosis.value for item in metrics],
        "test_notes": [item.test_notes for item in metrics],
        "test_positives": [item.test_positives for item in metrics],
        "precision": [item.decision.precision for item in metrics],
        "recall": [item.decision.recall for item in metrics],
        "f1": [item.decision.f1 for item in metrics],
        "accuracy": [item.decision.accuracy for item in metrics],
        "roc_auc_mean": [item.roc_auc.mean for item in metrics],
        "roc_auc_sd": [item.roc_auc.sd for item in metrics],
        "pr_auc_mean": [item.pr_auc.mean for item in metrics],
        "pr_auc_sd": [item.pr_auc.sd for item in metrics],
    }


@dataclass(frozen=True)
class ParquetMetricsTable:
    """Tabulka metrik v souboru parquet, jeden řádek na řádek matice a diagnózu."""

    path: Path

    def write(self, metrics: Sequence[DiagnosisMetrics]) -> None:
        """Zapíše řádky v daném pořadí, nadřazený adresář založí."""
        write_table(self.path, _metric_columns(metrics), SCHEMA)

    def read(self) -> tuple[DiagnosisMetrics, ...]:
        """Přečte řádky tabulky v pořadí souboru.

        Returns:
            Metriky s diagnózou jako výčtem.
        """
        table = read_table(self.path, SCHEMA)
        return tuple(self._metrics(row) for row in table.to_pylist())

    def _metrics(self, row: dict[str, Any]) -> DiagnosisMetrics:
        return DiagnosisMetrics(
            row["row_id"],
            parse_diagnosis(self.path, row["diagnosis"]),
            row["test_notes"],
            row["test_positives"],
            DecisionMetrics(
                row["precision"],
                row["recall"],
                row["f1"],
                row["accuracy"],
            ),
            FoldSpread(row["roc_auc_mean"], row["roc_auc_sd"]),
            FoldSpread(row["pr_auc_mean"], row["pr_auc_sd"]),
        )


RUN_SCHEMA: Final = pa.schema([
    *SCHEMA,
    *(
        pa.field(name, pa.string(), nullable=False)
        for name in (
            "evaluation_manifest_sha256",
            "metrics_sha256",
            "dataset_sha256",
            "split_sha256",
            "evaluation_commit",
        )
    ),
    pa.field("evaluation_dirty", pa.bool_(), nullable=False),
])


@dataclass(frozen=True)
class ParquetRunTable:
    """Zapisovač metrik a provenance všech řádků matice."""

    path: Path

    def write(self, records: Sequence[RunRecord]) -> None:
        """Zapíše záznamy v pořadí vstupu s pevným schématem."""
        columns = _metric_columns([item.metrics for item in records])
        columns.update({
            name: [getattr(item, name) for item in records]
            for name in (
                "evaluation_manifest_sha256",
                "metrics_sha256",
                "dataset_sha256",
                "split_sha256",
            )
        })
        columns["evaluation_commit"] = [
            item.evaluation_source.commit for item in records
        ]
        columns["evaluation_dirty"] = [item.evaluation_source.dirty for item in records]
        write_table(self.path, columns, RUN_SCHEMA)
