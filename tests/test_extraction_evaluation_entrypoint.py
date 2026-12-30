"""Evaluace konstruované kohorty a odmítnutí nekonzistentní provenance."""

from __future__ import annotations

import json
import logging
from dataclasses import replace
from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from mediparse.domain.note_slots import SlotManifest
from mediparse.entrypoints.entity_extraction import run as extract
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.entrypoints.extraction_evaluation import ExtractionEvaluationPaths, run
from mediparse.infrastructure.duckdb_reference import SCHEMA
from mediparse.infrastructure.file_digest import file_sha256
from mediparse.infrastructure.json_file import JsonModelFile
from mediparse.infrastructure.note_texts_parquet import NoteTextTable
from mediparse.infrastructure.table_provenance import (
    verified_table_provenance,
    write_table_provenance,
)
from tests.note_slots_support import NOTES, extraction_paths
from tests.support import fixed_revision
from tests.text_table_gap_support import REFERENCE, reference_manifest

if TYPE_CHECKING:
    from pathlib import Path


def _inputs(root: Path) -> ExtractionEvaluationPaths:
    paths = extraction_paths(root)
    NoteTextTable(paths.cohort).write([
        *NOTES,
        ("synthetic-note-e", "Discharge Diagnosis:\nDiabetes.\n"),
    ])
    for method in ("rules", "rules-strip"):
        assert (
            extract(
                paths=replace(
                    paths,
                    slots=root / f"{method}.parquet",
                    manifest=root / f"{method}.json",
                ),
                strip=method == "rules-strip",
                environ={},
                revision=fixed_revision,
            )
            is ExitCode.OK
        )
    discharge = root / "discharge.parquet"
    diagnoses = root / "diagnoses_icd.parquet"
    pq.write_table(
        pa.table({
            "note_id": [f"synthetic-note-{key}" for key in "abcde"],
            "hadm_id": [1, 2, 3, 4, 5],
        }),
        discharge,
    )
    pq.write_table(
        pa.table({"hadm_id": [1, 2, 3, 4, 5], "icd_version": [9, 9, 10, 10, 10]}),
        diagnoses,
    )
    for path in (discharge, diagnoses):
        write_table_provenance(
            path,
            source=f"https://mediparse.invalid/synthetic/{path.stem}",
            source_sha256="0" * 64,
        )
    reference = root / "reference.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {"note_id": note, "entity_class": cls, "entity": key}
                for note, cls, key in REFERENCE
            ],
            schema=SCHEMA,
        ),
        reference,
    )
    slots = SlotManifest.model_validate_json(
        (root / "rules.json").read_text(encoding="utf-8")
    )
    reference_file = root / "reference.json"
    JsonModelFile(reference_file).write(
        reference_manifest(
            slots,
            file_sha256(reference),
            notes=5,
            sources={
                path.stem: verified_table_provenance(path)
                for path in (discharge, diagnoses)
            },
        )
    )
    out = root / "out"
    return ExtractionEvaluationPaths(
        methods=("rules", "rules-strip"),
        slots=(root / "rules.parquet", root / "rules-strip.parquet"),
        slots_manifests=(root / "rules.json", root / "rules-strip.json"),
        reference=reference,
        reference_manifest=reference_file,
        discharge=discharge,
        diagnoses=diagnoses,
        lexicon=paths.lexicon,
        categories=paths.categories,
        selection=paths.selection,
        summary=out / "summary.parquet",
        entities=out / "entities.parquet",
        overlaps=out / "overlaps.parquet",
        manifest=out / "manifest.json",
    )


def test_evaluation_of_constructed_cohort(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Hodnoty tabulek souhlasí s ručními součty T5 a nenesou identifikátory."""
    paths = _inputs(tmp_path)
    with caplog.at_level(logging.INFO):
        assert run(paths=paths, environ={}, revision=fixed_revision) is ExitCode.OK
    summary = pq.read_table(paths.summary).to_pylist()
    for method, scope, statuses, era, counts in [
        ("rules", "selected", "counted", None, (6, 3, 2, 4 / 9)),
        ("rules", "candidates", "counted", None, (7, 3, 2, 2 / 5)),
        ("rules", "candidates", "affirmed", None, (5, 3, 1, 1 / 4)),
        ("rules", "selected", "counted", "icd9", (3, 2, 1, 2 / 5)),
        ("rules", "selected", "counted", "icd10", (3, 1, 1, 1 / 2)),
        ("rules-strip", "selected", "counted", None, (5, 3, 2, 1 / 2)),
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
                    "category": "diagnoses",
                }.items()
            )
        )
        assert tuple(
            row[k] for k in ("text", "reference", "both", "f1")
        ) == pytest.approx(counts)
    drug = next(
        row
        for row in summary
        if all(
            row[k] == v
            for k, v in {
                "method": "rules",
                "scope": "selected",
                "statuses": "counted",
                "era": None,
                "category": "hospital_medications",
            }.items()
        )
    )
    assert tuple(drug[k] for k in ("text", "reference", "both", "f1")) == (
        1,
        3,
        1,
        1 / 2,
    )
    assert all(
        "rules-strip" not in row["methods"]
        for row in pq.read_table(paths.overlaps).to_pylist()
    )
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
        ("rules_excluded", "excluded_sections"),
        ("strip_empty", "excluded_sections"),
        ("slot_count", "counts"),
        ("reference_count", "counts"),
        ("outside_rules", "mimo pravidla"),
    ],
)
def test_foreign_or_inconsistent_input_is_refused(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, case: str, reason: str
) -> None:
    """Každá porušená podmínka T6 zastaví zápis s konkrétním důvodem."""
    paths = _inputs(tmp_path)
    if case in {"slots", "reference", "diagnoses", "discharge"}:
        path = paths.slots[1] if case == "slots" else getattr(paths, case)
        path.write_bytes(path.read_bytes() + b"changed")
    elif case == "missing_rules":
        paths = replace(
            paths,
            methods=("rules-strip",),
            slots=paths.slots[1:],
            slots_manifests=paths.slots_manifests[1:],
        )
    else:
        is_reference = case in {"reference_count", "missing_source"}
        path = (
            paths.reference_manifest
            if is_reference
            else paths.slots_manifests[0 if case == "rules_excluded" else 1]
        )
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if case == "missing_source":
            del manifest["sources"]["diagnoses_icd"]
        elif case == "config":
            manifest["configs_sha256"]["assertion"] = "0" * 64
        elif case in {"rules_excluded", "strip_empty"}:
            manifest["excluded_sections"] = (
                ["discharge_diagnosis"] if case == "rules_excluded" else []
            )
        elif case == "slot_count":
            manifest["counts"]["diagnoses"]["copd"]["affirmed"] += 1
        elif case == "reference_count":
            manifest["counts"]["diagnoses"]["copd"] += 1
        elif case == "outside_rules":
            table = pq.read_table(paths.slots[1])
            row = next(row for row in table.to_pylist() if row["entity"] == "copd")
            row["note_id"] = "synthetic-note-e"
            row["status"] = "affirmed"
            pq.write_table(
                pa.Table.from_pylist([*table.to_pylist(), row], schema=table.schema),
                paths.slots[1],
            )
            manifest["slots_sha256"] = file_sha256(paths.slots[1])
            manifest["counts"]["diagnoses"]["copd"]["affirmed"] += 1
        path.write_text(json.dumps(manifest), encoding="utf-8")
    assert run(paths=paths, environ={}, revision=fixed_revision) is ExitCode.REFUSED
    assert reason in caplog.text
    assert not paths.summary.parent.exists()
