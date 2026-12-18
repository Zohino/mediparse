"""Tabulka běhů ověřuje původ agregátů před jediným zápisem."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pyarrow.parquet as pq
import pytest

from mediparse.application.run_table import EvaluatedRow, RunTable, verified_rows
from mediparse.domain.inputs import InvalidInputError
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.entrypoints.run_table import RunTablePaths, run
from mediparse.infrastructure.file_digest import FileArtifact, file_sha256
from mediparse.infrastructure.json_file import write_model
from mediparse.infrastructure.metrics_table import ParquetMetricsTable
from tests.manifest_support import METRIC_ROWS, evaluation_manifest
from tests.support import FixedArtifact, FixedInput

if TYPE_CHECKING:
    from pathlib import Path


def _rows(
    *,
    second_fields: dict[str, object] | None = None,
    metrics_row: str = "other",
    metrics_digest: str = "c" * 64,
) -> tuple[EvaluatedRow, ...]:
    first = evaluation_manifest()
    second = first.model_copy(update={"row_id": "other", **(second_fields or {})})
    metrics = tuple(replace(m, row_id=metrics_row) for m in METRIC_ROWS)
    return (
        EvaluatedRow(
            FixedInput(first, sha256="1" * 64),
            Mock(read=Mock(return_value=METRIC_ROWS)),
            FixedArtifact(digest=first.metrics_sha256),
        ),
        EvaluatedRow(
            FixedInput(second, sha256="2" * 64),
            Mock(read=Mock(return_value=metrics)),
            FixedArtifact(digest=metrics_digest),
        ),
    )


def test_run_table_keeps_input_order_and_digests() -> None:
    """Dvě evaluace se skládají v pořadí se všemi otisky a revizí evaluátoru."""
    first = evaluation_manifest()
    sink = Mock()
    step = RunTable(_rows(), sink)
    result = step.run()
    assert [r.metrics.row_id for r in result] == [
        "smoketest",
        "smoketest",
        "other",
        "other",
    ]
    assert [r.evaluation_manifest_sha256 for r in result] == ["1" * 64] * 2 + [
        "2" * 64
    ] * 2
    for record in result:
        assert record.metrics_sha256 == first.metrics_sha256
        assert record.dataset_sha256 == first.dataset_sha256
        assert record.split_sha256 == first.split_sha256
        assert record.evaluation_source == first.environment.source
    sink.write.assert_called_once_with(result)


@pytest.mark.parametrize(
    ("second_fields", "metrics_row", "metrics_digest", "message"),
    [
        ({}, "other", "f" * 64, "nesouhlasí metrics_sha256"),
        ({}, "foreign", "c" * 64, "metriky mají jiný row_id"),
        ({"row_id": "smoketest"}, "other", "c" * 64, "Opakovaný row_id"),
        ({"dataset_sha256": "f" * 64}, "other", "c" * 64, "různý dataset_sha256"),
        ({"split_sha256": "f" * 64}, "other", "c" * 64, "nebo split_sha256"),
    ],
)
def test_run_table_refuses(
    second_fields: dict[str, object],
    metrics_row: str,
    metrics_digest: str,
    message: str,
) -> None:
    """Každý neplatný vstup se odmítne s konkrétní příčinou před zápisem."""
    sink = Mock()
    rows = _rows(
        second_fields=second_fields,
        metrics_row=metrics_row,
        metrics_digest=metrics_digest,
    )
    with pytest.raises(InvalidInputError, match=message):
        RunTable(rows, sink).run()
    sink.write.assert_not_called()


def _write_evaluation(root: Path) -> RunTablePaths:
    metrics = root / "metrics.parquet"
    manifest = root / "evaluation.json"
    output = root / "runs.parquet"
    ParquetMetricsTable(metrics).write(METRIC_ROWS)
    write_model(
        manifest,
        evaluation_manifest().model_copy(
            update={"metrics_sha256": file_sha256(metrics)}
        ),
    )
    return RunTablePaths(metrics=(metrics,), evaluations=(manifest,), output=output)


def test_entrypoint_writes_runs_and_refuses_changed_metrics(tmp_path: Path) -> None:
    """Skutečné soubory se složí a změněný otisk metrik zastaví další výstup."""
    paths = _write_evaluation(tmp_path)
    assert run(paths=paths) is ExitCode.OK
    records = pq.read_table(paths.output).to_pylist()
    assert [r["diagnosis"] for r in records] == ["diabetes", "copd"]
    assert (
        records[0]["evaluation_manifest_sha256"]
        == FileArtifact(paths.evaluations[0]).sha256()
    )
    paths.metrics[0].write_bytes(b"changed")
    missing = tmp_path / "refused.parquet"
    assert run(paths=replace(paths, output=missing)) is ExitCode.REFUSED
    assert not missing.exists()


def test_run_table_reads_public_results_in_guarded_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Veřejné agregáty v podadresáři řádku lze číst i v CI bez značky syntetiky."""
    experiment = tmp_path / "experiment"
    paths = replace(
        _write_evaluation(experiment / "smoketest"), output=experiment / "runs.parquet"
    )
    monkeypatch.setenv("CI", "true")
    assert not list(tmp_path.rglob("synthetic.json"))

    assert run(paths=paths) is ExitCode.OK
    assert paths.output.is_file()


def test_verified_rows_keep_manifest_and_records() -> None:
    """Sdílené ověření uchová načtený manifest i záznamy řádku."""
    rows = _rows()
    result = verified_rows(rows)
    assert result[0].manifest == rows[0].manifest.read()
    assert result[0].manifest.sha256 == "1" * 64
    assert tuple(record.metrics for record in result[0].records) == METRIC_ROWS
    assert (
        tuple(record.metrics for record in result[1].records) == rows[1].metrics.read()
    )
