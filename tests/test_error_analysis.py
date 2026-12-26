"""Ruční počty FX, ochrana původu a kontrakty rozboru chyb."""

from __future__ import annotations

from dataclasses import replace
from itertools import product
from typing import TYPE_CHECKING, cast
from unittest.mock import Mock

import pyarrow.parquet as pq
import pytest

from mediparse.domain.assertion import AssertionStatus
from mediparse.domain.classification_errors import Outcome
from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.inputs import InvalidInputError
from mediparse.infrastructure.classification_errors_table import (
    EXAMPLES_SCHEMA,
    MENTION_ERRORS_SCHEMA,
    VARIANT_ERRORS_SCHEMA,
    ParquetMentionCounts,
    ParquetMisclassifications,
    ParquetVariantCounts,
)
from tests.error_analysis_support import error_step
from tests.manifest_support import CONTRACTS
from tests.support import FixedArtifact

if TYPE_CHECKING:
    from pathlib import Path

    from mediparse.domain.gazetteer import Gazetteer


def test_counts_match_hand_table(gazetteer: Gazetteer, tmp_path: Path) -> None:
    """Plný součin, nuly i soukromé chyby odpovídají ručnímu FX."""
    step = error_step(gazetteer)
    step.run()
    counts = cast("Mock", step.mention_sink).write.call_args.args[0]
    actual = {(c.row_id, c.diagnosis, c.outcome, c.mention): c.notes for c in counts}
    expected: dict[tuple[str, str, str, str | None], int] = dict.fromkeys(
        product(
            ("en-classical", "en-classical-novariants"),
            Diagnosis,
            Outcome,
            (*AssertionStatus, None),
        ),
        0,
    )
    for row in ("en-classical", "en-classical-novariants"):
        for diagnosis in set(Diagnosis) - {Diagnosis.PNEUMONIA}:
            expected[row, diagnosis, "tn", None] = 8
    for row, values in (
        (
            "en-classical",
            (
                ("tp", "affirmed", 1),
                ("fp", "affirmed", 1),
                ("fp", "negated", 1),
                ("fp", None, 1),
                ("fp", "uncertain", 1),
                ("fn", None, 1),
                ("fn", "affirmed", 1),
                ("tn", "negated", 1),
            ),
        ),
        (
            "en-classical-novariants",
            (
                ("tp", "affirmed", 1),
                ("fp", None, 1),
                ("fn", None, 1),
                ("fn", "affirmed", 1),
                ("tn", "affirmed", 1),
                ("tn", "uncertain", 1),
                ("tn", "negated", 2),
            ),
        ),
    ):
        for outcome, mention, notes in values:
            expected[row, "pneumonia", outcome, mention] = notes
    assert actual == expected
    variants = cast("Mock", step.variant_sink).write.call_args.args[0]
    assert {(c.row_id, c.variant, c.outcome): c.notes for c in variants if c.notes} == {
        ("en-classical", "PNA", "fp"): 1,
        ("en-classical", "PNA", "fn"): 1,
        ("en-classical-novariants", "PNA", "tn"): 1,
        ("en-classical-novariants", "PNA", "fn"): 1,
    }
    assert len(variants) == 2 * 15 * 4
    errors = cast("Mock", step.example_sink).write.call_args.args[0]
    path = tmp_path / "errors.parquet"
    ParquetMisclassifications(path).write(errors)
    table = pq.read_table(path)
    for row, size in (("en-classical", 6), ("en-classical-novariants", 3)):
        selected = [error for error in table.to_pylist() if error["row_id"] == row]
        assert len(selected) == size
        assert sum(error["mention_start"] is None for error in selected) == 2
        assert all(
            (error["mention_start"] is None) == (error["mention"] == "absent")
            for error in selected
        )
    assert table.schema == EXAMPLES_SCHEMA
    assert "text" not in table.column_names
    manifest = cast("Mock", step.manifest).write.call_args.args[0]
    assert manifest.dataset_sha256 == step.cohort_file.sha256()
    assert manifest.configs_sha256 == {"terms": step.configs["terms"].sha256()}
    assert manifest.evaluation_manifests == {
        row.evaluated.manifest.read().value.row_id: row.evaluated.manifest.read().sha256
        for row in step.rows
    }
    assert manifest.mentions_sha256 == step.mention_file.sha256()
    assert manifest.variants_sha256 == step.variant_file.sha256()
    assert manifest.examples_sha256 == step.example_file.sha256()


@pytest.mark.parametrize(
    ("corruption", "message"),
    [
        ("digest", "predictions_sha256"),
        ("accuracy", "neodpovídají ověřeným metrikám"),
        ("test_notes", "neodpovídají ověřeným metrikám"),
        ("test_positives", "neodpovídají ověřeným metrikám"),
        ("recall", "neodpovídají ověřeným metrikám"),
        ("unknown", r"Počet predikcí bez zprávy v kohortě: 20\."),
    ],
)
def test_foreign_inputs_refused(
    gazetteer: Gazetteer,
    corruption: str,
    message: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Jiný původ, metriky a zpráva mimo kohortu zabrání všem zápisům."""
    step = error_step(gazetteer)
    row = step.rows[0]
    if corruption in {"accuracy", "test_notes", "test_positives", "recall"}:
        metrics = row.evaluated.metrics.read()
        original = next(
            metric for metric in metrics if metric.diagnosis is Diagnosis.PNEUMONIA
        )
        if corruption in {"test_notes", "test_positives"}:
            changed = replace(
                original,
                **{corruption: {"test_notes": 7, "test_positives": 2}[corruption]},
            )
        else:
            changed = replace(
                original,
                decision=replace(
                    original.decision,
                    **{corruption: {"accuracy": 0.5, "recall": 0.0}[corruption]},
                ),
            )
        metrics = tuple(changed if metric is original else metric for metric in metrics)
        row = replace(
            row,
            evaluated=replace(
                row.evaluated, metrics=Mock(read=Mock(return_value=metrics))
            ),
        )
    else:
        file = row.predictions[0]
        if corruption == "digest":
            file = replace(file, file=FixedArtifact(digest="0" * 64))
        else:
            predictions = tuple(
                replace(p, note_id="99-DS-1", subject_id=99) for p in file.source.read()
            )
            file = replace(file, source=Mock(read=Mock(return_value=predictions)))
        row = replace(row, predictions=(file, *row.predictions[1:]))
    step = replace(step, rows=(row, *step.rows[1:]))
    with pytest.raises(InvalidInputError, match=message) as error:
        step.run()
    assert "99-DS-1" not in str(error.value)
    assert "99-DS-1" not in caplog.text
    if corruption == "digest":
        cast("Mock", step.notes).stream.assert_not_called()
    for sink in (
        step.mention_sink,
        step.variant_sink,
        step.example_sink,
        step.manifest,
    ):
        cast("Mock", sink).write.assert_not_called()


def test_contract_fixtures_match_writers(gazetteer: Gazetteer, tmp_path: Path) -> None:
    """Obě fixture pro R jsou přesným výstupem zapisovačů FX."""
    step = error_step(gazetteer)
    step.run()
    for name, sink, writer, schema in (
        (
            "classification_errors",
            step.mention_sink,
            ParquetMentionCounts,
            MENTION_ERRORS_SCHEMA,
        ),
        (
            "variant_errors",
            step.variant_sink,
            ParquetVariantCounts,
            VARIANT_ERRORS_SCHEMA,
        ),
    ):
        path = tmp_path / f"{name}.parquet"
        writer(path).write(*cast("Mock", sink).write.call_args.args)
        assert path.read_bytes() == (CONTRACTS / path.name).read_bytes()
        assert pq.read_schema(path) == schema
