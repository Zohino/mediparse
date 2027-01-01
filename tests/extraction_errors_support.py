"""Konstruované vstupy a ruční součty rozboru S85."""

from __future__ import annotations

import json
from dataclasses import fields
from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.parquet as pq

from mediparse.entrypoints.entity_extraction import ExtractionConfigPaths
from mediparse.entrypoints.extraction_errors import ExtractionErrorsPaths
from mediparse.infrastructure.file_digest import file_sha256
from tests.note_slots_support import extraction_paths
from tests.text_table_gap_support import evaluation_inputs

if TYPE_CHECKING:
    from pathlib import Path


def errors_inputs(root: Path) -> ExtractionErrorsPaths:
    """Připraví dvě cesty, z modelové odebere heparin.

    Returns:
        Cesty včetně aktualizovaného manifestu modelu.
    """
    inputs = evaluation_inputs(root)
    table = pq.read_table(inputs.slots[1])
    rows = [row for row in table.to_pylist() if row["entity"] != "heparin"]
    pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), inputs.slots[1])
    path = inputs.slots_manifests[1]
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["slots_sha256"] = file_sha256(inputs.slots[1])
    manifest["counts"]["hospital_medications"]["heparin"]["affirmed"] = 0
    path.write_text(json.dumps(manifest), encoding="utf-8")
    extraction = extraction_paths(root)
    out = root / "errors"
    return ExtractionErrorsPaths(
        **{
            field.name: getattr(extraction, field.name)
            for field in fields(ExtractionConfigPaths)
        },
        cohort=extraction.cohort,
        methods=inputs.methods,
        slots=inputs.slots,
        slots_manifests=inputs.slots_manifests,
        reference=inputs.reference,
        reference_manifest=inputs.reference_manifest,
        evidence=root / "evidence.parquet",
        errors=out / "errors.parquet",
        expressions=out / "expressions.parquet",
        cues=out / "cues.parquet",
        manifest=out / "manifest.json",
    )
