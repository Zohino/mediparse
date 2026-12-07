"""Tabulka běhů ověřuje původ agregátů před jediným zápisem."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pyarrow.parquet as pq
import pytest

from mediparse.application.run_table import EvaluatedRow, RunTable
from mediparse.domain.inputs import InvalidInputError
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.entrypoints.run_table import RunTablePaths, run
from mediparse.infrastructure.file_digest import FileArtifact, file_sha256
from mediparse.infrastructure.json_file import write_model
from mediparse.infrastructure.metrics_table import ParquetMetricsTable
from tests.support import FixedArtifact, FixedInput
from tests.test_metrics_table import METRICS_FIXTURE_ROWS
from tests.test_run_manifest_fixtures import evaluation_manifest

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize(
    "change",
    [None, "metrics_sha256", "row_id", "duplicate", "dataset_sha256", "split_sha256"],
)
def test_run_table_validates_before_writing(change: str | None) -> None:
    """Dvě evaluace se skládají v pořadí a každá neshoda odmítne celý zápis."""
    first = evaluation_manifest()
    second = first.model_copy(update={"row_id": "other"})
    if change in {"dataset_sha256", "split_sha256"}:
        second = second.model_copy(update={change: "f" * 64})
    if change == "duplicate":
        second = first
    metrics = tuple(
        replace(m, row_id=second.row_id if change != "row_id" else "foreign")
        for m in METRICS_FIXTURE_ROWS[:2]
    )
    sink = Mock()
    step = RunTable(
        (
            EvaluatedRow(
                FixedInput(first, sha256="1" * 64),
                Mock(read=Mock(return_value=METRICS_FIXTURE_ROWS[:2])),
                FixedArtifact(digest=first.metrics_sha256),
            ),
            EvaluatedRow(
                FixedInput(second, sha256="2" * 64),
                Mock(read=Mock(return_value=metrics)),
                FixedArtifact(
                    digest="f" * 64
                    if change == "metrics_sha256"
                    else second.metrics_sha256
                ),
            ),
        ),
        sink,
    )
    if change:
        with pytest.raises(InvalidInputError):
            step.run()
        sink.write.assert_not_called()
        return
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


def test_entrypoint_writes_runs_and_refuses_changed_metrics(tmp_path: Path) -> None:
    """Skutečné soubory se složí a změněný otisk metrik zastaví další výstup."""
    metrics = tmp_path / "metrics.parquet"
    manifest = tmp_path / "evaluation.json"
    output = tmp_path / "runs.parquet"
    ParquetMetricsTable(metrics).write(METRICS_FIXTURE_ROWS[:2])
    write_model(
        manifest,
        evaluation_manifest().model_copy(
            update={"metrics_sha256": file_sha256(metrics)}
        ),
    )
    paths = RunTablePaths(metrics=(metrics,), evaluations=(manifest,), output=output)
    assert run(environ={}, paths=paths) is ExitCode.OK
    records = pq.read_table(output).to_pylist()
    assert [r["diagnosis"] for r in records] == ["diabetes", "copd"]
    assert records[0]["evaluation_manifest_sha256"] == FileArtifact(manifest).sha256()
    metrics.write_bytes(b"changed")
    missing = tmp_path / "refused.parquet"
    assert run(environ={}, paths=replace(paths, output=missing)) is ExitCode.REFUSED
    assert not missing.exists()
