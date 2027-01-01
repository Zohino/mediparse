"""Konstruované vstupy a ruční součty rozboru S85."""

from __future__ import annotations

import json
from dataclasses import fields
from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.parquet as pq

from mediparse.domain.assertion import AssertionStatus
from mediparse.domain.extraction_entity import Entity
from mediparse.domain.extraction_errors import (
    Cause,
    CueCount,
    ErrorCount,
    ExpressionCount,
)
from mediparse.domain.extraction_scope import EntityClass
from mediparse.domain.outcome import Outcome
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


def error_tables() -> tuple[list[ErrorCount], list[ExpressionCount], list[CueCount]]:
    """Přepíše ruční data T4 do veřejných doménových řádků.

    Returns:
        Příčiny, výrazy a signály pro kontrakty Python → R.
    """
    entities = {}
    for cls, keys in (
        (
            "diagnoses",
            ("diabetes", "copd", "atrial_fibrillation", "sepsis", "pneumonia"),
        ),
        ("drugs", ("heparin", "magnesium citrate", "aspirin")),
        ("procedures", ("216",)),
        ("symptoms", ("R07",)),
    ):
        entities.update({key: Entity(EntityClass(cls), key) for key in keys})
    errors = []
    for method in ("rules", "stanza-i2b2"):
        for key, outcome, cause in (
            ("diabetes", "tp", "unexplained"),
            ("heparin", "tp", "unexplained"),
            ("216", "tp", "unexplained"),
            ("copd", "tp", "uncertain"),
            ("copd", "fp", "contradicted"),
            ("copd", "fp", "unexplained"),
            ("atrial_fibrillation", "fp", "uncertain"),
            ("sepsis", "fp", "unexplained"),
            ("magnesium citrate", "fp", "other_category"),
            ("aspirin", "fn", "other_category"),
            ("aspirin", "fn", "no_term"),
            ("pneumonia", "fn", "negated"),
        ):
            entity = entities[key]
            category = (
                "hospital_medications"
                if entity.entity_class == "drugs"
                else entity.entity_class.value
            )
            missed = method == "stanza-i2b2" and key == "heparin"
            errors.append(
                ErrorCount(
                    method,
                    category,
                    entity,
                    key not in {"sepsis", "magnesium citrate"},
                    Outcome.FALSE_NEGATIVE if missed else Outcome(outcome),
                    Cause.MODEL_MISSED if missed else Cause(cause),
                    1,
                )
            )
    errors.sort(
        key=lambda row: (row.method, row.category, row.entity, row.outcome, row.cause)
    )
    expressions = []
    for key, expression, counts in (
        ("copd", "COPD", (3, 1, 3, 1)),
        ("diabetes", "diabetes", (1, 1, 1, 1)),
        ("heparin", "heparin", (1, 1, 1, 1)),
        ("216", "intubated", (1, 1, 1, 1)),
        ("atrial_fibrillation", "atrial fibrillation", (1, 0, 1, 0)),
        ("sepsis", "sepsis", (1, 0, 1, 0)),
        ("magnesium citrate", "magnesium citrate", (1, 0, 1, 0)),
    ):
        entity = entities[key]
        category = (
            "hospital_medications"
            if entity.entity_class == "drugs"
            else entity.entity_class.value
        )
        expressions.append(
            ExpressionCount(
                category,
                entity,
                expression,
                key not in {"sepsis", "magnesium citrate"},
                *counts,
            )
        )
    expressions.sort(key=lambda row: (row.category, row.entity, row.expression))
    cues = []
    for key, status, cue, counts in (
        ("pneumonia", "negated", "no", (2, 1, 0, 0)),
        ("copd", "uncertain", "possible", (1, 1, 2, 0)),
        ("atrial_fibrillation", "uncertain", "possible", (1, 0, 0, 0)),
        ("R07", "hypothetical", "return for", (1, 0, 0, 0)),
    ):
        entity = entities[key]
        cues.append(
            CueCount(
                entity.entity_class.value,
                entity,
                AssertionStatus(status),
                cue,
                key in {"pneumonia", "copd", "atrial_fibrillation", "R07"},
                *counts,
            )
        )
    cues.sort(key=lambda row: (row.category, row.entity, row.status, row.cue))
    return errors, expressions, cues
