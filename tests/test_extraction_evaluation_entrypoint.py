"""Evaluace konstruované kohorty a odmítnutí nekonzistentní provenance."""

from __future__ import annotations

import json
import logging
from dataclasses import replace
from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from mediparse.entrypoints.exit_code import ExitCode
from mediparse.entrypoints.extraction_evaluation import run
from mediparse.infrastructure.file_digest import file_sha256
from tests.extraction_evaluation_support import evaluation_inputs
from tests.support import fixed_revision

if TYPE_CHECKING:
    from pathlib import Path


def test_evaluation_of_constructed_cohort(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Hodnoty tabulek souhlasí s ručními součty T5 a nenesou identifikátory."""
    paths = evaluation_inputs(tmp_path)
    with caplog.at_level(logging.INFO):
        assert run(paths=paths, environ={}, revision=fixed_revision) is ExitCode.OK
    summary = pq.read_table(paths.summary).to_pylist()
    for category, method, scope, statuses, era, counts in [
        ("diagnoses", "rules", "selected", "counted", None, (5, 3, 2, 1 / 2)),
        ("diagnoses", "rules", "candidates", "counted", None, (6, 3, 2, 4 / 9)),
        ("diagnoses", "rules", "candidates", "affirmed", None, (4, 3, 1, 2 / 7)),
        ("diagnoses", "rules", "selected", "counted", "icd9", (3, 2, 1, 2 / 5)),
        ("diagnoses", "rules", "selected", "counted", "icd10", (2, 1, 1, 2 / 3)),
        (
            "hospital_medications",
            "rules",
            "selected",
            "counted",
            None,
            (1, 3, 1, 1 / 2),
        ),
    ]:
        row = next(
            row
            for row in summary
            if all(
                row[k] == v
                for k, v in {
                    "method": method,
                    "scope": scope,
                    "statuses": statuses,
                    "era": era,
                    "category": category,
                }.items()
            )
        )
        assert tuple(
            row[k] for k in ("text", "reference", "both", "f1")
        ) == pytest.approx(counts)
    assert {row["methods"] for row in pq.read_table(paths.overlaps).to_pylist()} == {
        "",
        "rules+stanza-i2b2",
    }
    for path in (paths.summary, paths.entities, paths.overlaps):
        assert "synthetic-note-" not in str(pq.read_table(path).to_pylist())
    assert (
        "synthetic-note-"
        not in paths.manifest.read_text(encoding="utf-8") + caplog.text
    )


@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("slots", "slots_sha256"),
        ("reference", "reference_sha256"),
        ("diagnoses", "diagnoses_icd"),
        ("discharge", "discharge"),
        ("missing_source", "diagnoses_icd"),
        ("config", "configs_sha256"),
        ("missing_rules", "rules"),
        ("rules_mentions", "mentions_sha256"),
        ("model_without_mentions", "mentions_sha256"),
        ("slot_count", "counts"),
        ("reference_count", "counts"),
        ("outside_rules", "mimo pravidla"),
        ("affirmed_outside_rules", "mimo pravidla"),
    ],
)
def test_foreign_or_inconsistent_input_is_refused(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, case: str, reason: str
) -> None:
    """Každá porušená podmínka T6 zastaví zápis s konkrétním důvodem."""
    paths = evaluation_inputs(tmp_path)
    if case in {"slots", "reference", "diagnoses", "discharge"}:
        path = paths.slots[1] if case == "slots" else getattr(paths, case)
        path.write_bytes(path.read_bytes() + b"changed")
    elif case == "missing_rules":
        paths = replace(
            paths,
            methods=("stanza-i2b2",),
            slots=paths.slots[1:],
            slots_manifests=paths.slots_manifests[1:],
        )
    else:
        is_reference = case in {"reference_count", "missing_source"}
        path = (
            paths.reference_manifest
            if is_reference
            else paths.slots_manifests[0 if case == "rules_mentions" else 1]
        )
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if case == "missing_source":
            del manifest["sources"]["diagnoses_icd"]
        elif case == "config":
            manifest["configs_sha256"]["assertion"] = "0" * 64
        elif case in {"rules_mentions", "model_without_mentions"}:
            manifest["mentions_sha256"] = "0" * 64 if case == "rules_mentions" else None
        elif case == "slot_count":
            manifest["counts"]["diagnoses"]["copd"]["affirmed"] += 1
        elif case == "reference_count":
            manifest["counts"]["diagnoses"]["copd"] += 1
        elif case in {"outside_rules", "affirmed_outside_rules"}:
            table = pq.read_table(paths.slots[1])
            rows = table.to_pylist()
            if case == "outside_rules":
                row = next(row for row in rows if row["entity"] == "copd").copy()
                row["note_id"] = "synthetic-note-b"
                rows.append(row)
            else:
                row = next(
                    row
                    for row in rows
                    if row["entity"] == "copd" and row["note_id"] == "synthetic-note-c"
                )
                manifest["counts"]["diagnoses"]["copd"]["uncertain"] -= 1
            row["status"] = "affirmed"
            pq.write_table(
                pa.Table.from_pylist(rows, schema=table.schema), paths.slots[1]
            )
            manifest["slots_sha256"] = file_sha256(paths.slots[1])
            manifest["counts"]["diagnoses"]["copd"]["affirmed"] += 1
        path.write_text(json.dumps(manifest), encoding="utf-8")
    assert run(paths=paths, environ={}, revision=fixed_revision) is ExitCode.REFUSED
    assert reason in caplog.text
    assert "synthetic-note-" not in caplog.text
    assert not paths.summary.parent.exists()
