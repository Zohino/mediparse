"""Parquet adaptér metrik: pevné schéma a hodnoty z DiagnosisMetrics."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.evaluation import DecisionMetrics, DiagnosisMetrics, FoldSpread
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.run_table import RunRecord
from mediparse.infrastructure.metrics_table import (
    RUN_SCHEMA,
    SCHEMA,
    ParquetMetricsTable,
    ParquetRunTable,
)
from tests.support import REPOSITORY, REVISION

if TYPE_CHECKING:
    from pathlib import Path

METRICS_FIXTURE: Final = (
    REPOSITORY / "tests" / "fixtures" / "contracts" / "metrics.parquet"
)

METRICS_FIXTURE_ROWS = (
    DiagnosisMetrics(
        "smoketest",
        Diagnosis.DIABETES,
        40,
        12,
        DecisionMetrics(0.5, 0.25, 0.75, 0.875),
        FoldSpread(0.9, 0.1),
        FoldSpread(0.8, 0.2),
    ),
    DiagnosisMetrics(
        "smoketest",
        Diagnosis.COPD,
        40,
        10,
        DecisionMetrics(0.6, 0.3, 0.4, 0.85),
        FoldSpread(0.7, 0.1),
        FoldSpread(0.55, 0.2),
    ),
    DiagnosisMetrics(
        "smoketest",
        Diagnosis.CKD,
        40,
        8,
        DecisionMetrics(0.25, 0.125, 0.5, 0.9),
        FoldSpread(0.65, 0.1),
        FoldSpread(0.45, 0.2),
    ),
    DiagnosisMetrics(
        "smoketest",
        Diagnosis.PNEUMONIA,
        40,
        20,
        DecisionMetrics(1.0, 0.0, 0.0, 0.5),
        FoldSpread(0.5, 0.1),
        FoldSpread(0.5, 0.2),
    ),
    DiagnosisMetrics(
        "smoketest",
        Diagnosis.ATRIAL_FIBRILLATION,
        40,
        4,
        DecisionMetrics(0.125, 1.0, 0.2, 0.3),
        FoldSpread(0.95, 0.1),
        FoldSpread(0.9, 0.2),
    ),
)


def test_shared_metrics_fixture_matches_writer(tmp_path: Path) -> None:
    """Fixture vzniká zápisem METRICS_FIXTURE_ROWS přes ParquetMetricsTable.

    Čte ji i analysis/tests/testthat; při změně schématu ji přegenerujte
    a upravte nezávislou deklaraci konzumenta METRICS_COLUMNS v R.

    Přegenerování: ParquetMetricsTable(METRICS_FIXTURE).write(METRICS_FIXTURE_ROWS).
    """
    path = tmp_path / "metrics.parquet"
    ParquetMetricsTable(path).write(METRICS_FIXTURE_ROWS)

    assert pq.read_table(path).equals(pq.read_table(METRICS_FIXTURE))


def test_written_file_has_schema_and_values(tmp_path: Path) -> None:
    """Zapsaný soubor má přesně schéma a hodnoty, nadřazený adresář se založí."""
    path = tmp_path / "out" / "metrics.parquet"
    metrics = [
        DiagnosisMetrics(
            "row",
            Diagnosis.CKD,
            40,
            12,
            DecisionMetrics(0.5, 0.25, 0.75, 0.875),
            FoldSpread(0.9, 0.1),
            FoldSpread(0.8, 0.2),
        )
    ]

    ParquetMetricsTable(path).write(metrics)

    table = pq.read_table(path)
    assert table.schema.equals(SCHEMA)
    assert table.to_pylist() == [
        {
            "row_id": "row",
            "diagnosis": "ckd",
            "test_notes": 40,
            "test_positives": 12,
            "precision": 0.5,
            "recall": 0.25,
            "f1": 0.75,
            "accuracy": 0.875,
            "roc_auc_mean": 0.9,
            "roc_auc_sd": 0.1,
            "pr_auc_mean": 0.8,
            "pr_auc_sd": 0.2,
        }
    ]


def test_round_trip_keeps_order_and_types(tmp_path: Path) -> None:
    """Zápis a čtení vrátí stejné metriky ve stejném pořadí s diagnózou jako výčtem."""
    table = ParquetMetricsTable(tmp_path / "out" / "metrics.parquet")
    metrics = (
        DiagnosisMetrics(
            "row",
            Diagnosis.DIABETES,
            40,
            12,
            DecisionMetrics(0.5, 0.25, 0.75, 0.875),
            FoldSpread(0.9, 0.1),
            FoldSpread(0.8, 0.2),
        ),
        DiagnosisMetrics(
            "row",
            Diagnosis.CKD,
            38,
            9,
            DecisionMetrics(0.6, 0.35, 0.45, 0.5),
            FoldSpread(0.7, 0.1),
            FoldSpread(0.6, 0.2),
        ),
    )

    table.write(metrics)
    read = table.read()

    assert read == metrics
    assert isinstance(read[0].diagnosis, Diagnosis)


def test_missing_file_is_invalid_input(tmp_path: Path) -> None:
    """Chybějící soubor je InvalidInputError."""
    with pytest.raises(InvalidInputError, match="neexistuje"):
        ParquetMetricsTable(tmp_path / "missing.parquet").read()


def test_foreign_schema_is_invalid_input(tmp_path: Path) -> None:
    """Parquet s cizím schématem je InvalidInputError."""
    path = tmp_path / "foreign.parquet"
    pq.write_table(pa.table({"x": [1]}), path)

    with pytest.raises(InvalidInputError, match="schématu"):
        ParquetMetricsTable(path).read()


def test_non_parquet_file_is_invalid_input(tmp_path: Path) -> None:
    """Soubor, který není parquet, je InvalidInputError."""
    path = tmp_path / "text.parquet"
    path.write_text("ne parquet", encoding="utf-8")

    with pytest.raises(InvalidInputError, match="schématu"):
        ParquetMetricsTable(path).read()


def test_written_file_is_zstd_compressed(tmp_path: Path) -> None:
    """Tabulka se zapisuje se stejnou kompresí jako ostatní parquet repa."""
    path = tmp_path / "metrics.parquet"
    metrics = DiagnosisMetrics(
        "row",
        Diagnosis.CKD,
        40,
        12,
        DecisionMetrics(0.5, 0.25, 0.75, 0.875),
        FoldSpread(0.9, 0.1),
        FoldSpread(0.8, 0.2),
    )

    ParquetMetricsTable(path).write([metrics])

    assert pq.ParquetFile(path).metadata.row_group(0).column(0).compression == "ZSTD"


RUN_FIXTURE_ROWS = (
    RunRecord(
        DiagnosisMetrics(
            "en-classical",
            Diagnosis.DIABETES,
            40,
            12,
            DecisionMetrics(0.5, 0.25, 0.75, 0.875),
            FoldSpread(0.8, 0.283),
            FoldSpread(0.9, 0.141),
        ),
        "1" * 64,
        "c" * 64,
        "b" * 64,
        "c" * 64,
        REVISION,
    ),
    RunRecord(
        DiagnosisMetrics(
            "en-classical",
            Diagnosis.COPD,
            40,
            10,
            DecisionMetrics(0.6, 0.3, 0.4, 0.85),
            FoldSpread(0.7, 0.1),
            FoldSpread(0.55, 0.2),
        ),
        "1" * 64,
        "c" * 64,
        "b" * 64,
        "c" * 64,
        REVISION,
    ),
    RunRecord(
        DiagnosisMetrics(
            "en-classical-strip",
            Diagnosis.DIABETES,
            40,
            12,
            DecisionMetrics(0.7, 0.6, 0.65, 0.8),
            FoldSpread(0.85, 0.15),
            FoldSpread(0.75, 0.12),
        ),
        "2" * 64,
        "d" * 64,
        "b" * 64,
        "c" * 64,
        REVISION.model_copy(update={"dirty": True}),
    ),
    RunRecord(
        DiagnosisMetrics(
            "en-classical-strip",
            Diagnosis.COPD,
            40,
            10,
            DecisionMetrics(0.8, 0.5, 0.6, 0.9),
            FoldSpread(0.9, 0.05),
            FoldSpread(0.8, 0.1),
        ),
        "2" * 64,
        "d" * 64,
        "b" * 64,
        "c" * 64,
        REVISION.model_copy(update={"dirty": True}),
    ),
)
RUN_FIXTURE: Final = REPOSITORY / "tests/fixtures/contracts/runs.parquet"


def test_run_fixture_matches_writer(tmp_path: Path) -> None:
    """Kontrakt R je bajtově shodný s producentem.

    Přegenerování: ParquetRunTable(RUN_FIXTURE).write(RUN_FIXTURE_ROWS).
    """
    path = tmp_path / "runs.parquet"
    ParquetRunTable(path).write(RUN_FIXTURE_ROWS)
    assert path.read_bytes() == RUN_FIXTURE.read_bytes()
    assert pq.read_table(path).schema.equals(RUN_SCHEMA)
