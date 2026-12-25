"""Měření konstruované kohorty a odmítnutí cizí provenance S80."""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import replace
from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from mediparse.domain.note_slots import SlotManifest
from mediparse.domain.text_table_gap import TextTableGapManifest
from mediparse.entrypoints.entity_extraction import EntityExtractionPaths
from mediparse.entrypoints.entity_extraction import run as extract
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.entrypoints.text_table_gap import TextTableGapPaths, run
from mediparse.infrastructure.duckdb_reference import SCHEMA
from mediparse.infrastructure.note_texts_parquet import NoteTextTable
from tests.support import (
    REPOSITORY_ASSERTION_RULES,
    REPOSITORY_DIAGNOSIS_CANDIDATES,
    REPOSITORY_ENTITY_SELECTION,
    REPOSITORY_EXTRACTION_CATEGORIES,
    REPOSITORY_EXTRACTION_TERMS,
    REPOSITORY_SECTION_HEADERS,
    fixed_revision,
)
from tests.text_table_gap_support import (
    NOTES,
    REFERENCE,
    assert_summary,
    reference_manifest,
)

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def gap_paths(tmp_path: Path) -> TextTableGapPaths:
    """Vytvoří tabulky kohorty a manifesty se skutečnými otisky.

    Returns:
        Cesty připravené pro měření i porušení původu.
    """
    extraction = EntityExtractionPaths(
        cohort=tmp_path / "cohort.parquet",
        terms=REPOSITORY_EXTRACTION_TERMS,
        candidates=REPOSITORY_DIAGNOSIS_CANDIDATES,
        lexicon=REPOSITORY_SECTION_HEADERS,
        categories=REPOSITORY_EXTRACTION_CATEGORIES,
        selection=REPOSITORY_ENTITY_SELECTION,
        assertion=REPOSITORY_ASSERTION_RULES,
        slots=tmp_path / "slots.parquet",
        manifest=tmp_path / "slots.json",
    )
    NoteTextTable(extraction.cohort).write(NOTES)
    assert extract(paths=extraction, environ={}, revision=fixed_revision) is ExitCode.OK
    paths = TextTableGapPaths(
        slots=extraction.slots,
        reference=tmp_path / "reference.parquet",
        slots_manifest=extraction.manifest,
        reference_manifest=tmp_path / "reference.json",
        lexicon=extraction.lexicon,
        categories=extraction.categories,
        selection=extraction.selection,
        manifest=tmp_path / "gap.json",
    )
    pq.write_table(
        pa.Table.from_pylist(
            [dict(zip(SCHEMA.names, row, strict=True)) for row in REFERENCE],
            schema=SCHEMA,
        ),
        paths.reference,
    )
    slots = SlotManifest.model_validate_json(
        paths.slots_manifest.read_text(encoding="utf-8")
    )
    paths.reference_manifest.write_text(
        reference_manifest(
            slots, hashlib.sha256(paths.reference.read_bytes()).hexdigest()
        ).model_dump_json(),
        encoding="utf-8",
    )
    return paths


def test_gap_of_constructed_cohort(
    gap_paths: TextTableGapPaths, caplog: pytest.LogCaptureFixture
) -> None:
    """Skutečná extrakce a spojení dávají ruční orákulum T2 bez řádkových dat."""
    with caplog.at_level(logging.INFO):
        assert run(paths=gap_paths, environ={}, revision=fixed_revision) is ExitCode.OK
    content = gap_paths.manifest.read_text(encoding="utf-8")
    manifest = TextTableGapManifest.model_validate_json(content)
    assert manifest.notes == 4
    assert (
        manifest.cohort_sha256
        == hashlib.sha256(
            gap_paths.slots.with_name("cohort.parquet").read_bytes()
        ).hexdigest()
    )
    assert (
        manifest.configs_sha256
        == json.loads(gap_paths.slots_manifest.read_text(encoding="utf-8"))[
            "configs_sha256"
        ]
    )
    assert_summary(manifest.summary)
    for key in ("slots", "reference"):
        assert (
            getattr(manifest, key + "_sha256")
            == hashlib.sha256(getattr(gap_paths, key).read_bytes()).hexdigest()
        )
    assert "synthetic-note-" not in content + caplog.text


@pytest.mark.parametrize(
    "field",
    [
        "slots_sha256",
        "configs_sha256",
        "reference_sha256",
        "cohort_sha256",
        "terms_sha256",
        "candidates_sha256",
    ],
)
def test_foreign_input_is_refused(
    gap_paths: TextTableGapPaths, field: str, caplog: pytest.LogCaptureFixture
) -> None:
    """Každý předepsaný nesoulad původu zabrání zápisu manifestu T3."""
    if field in {"slots_sha256", "reference_sha256"}:
        getattr(gap_paths, field.removesuffix("_sha256")).write_bytes(
            b"foreign content"
        )
    elif field == "configs_sha256":
        selection = json.loads(gap_paths.selection.read_text(encoding="utf-8"))
        selection["entities"]["drugs"].append("magnesium citrate")
        path = gap_paths.manifest.parent / "selection.json"
        path.write_text(json.dumps(selection), encoding="utf-8")
        gap_paths = replace(gap_paths, selection=path)
    else:
        manifest = json.loads(gap_paths.reference_manifest.read_text(encoding="utf-8"))
        manifest[field] = "f" * 64
        gap_paths.reference_manifest.write_text(json.dumps(manifest), encoding="utf-8")
    assert run(paths=gap_paths, environ={}, revision=fixed_revision) is ExitCode.REFUSED
    assert field in caplog.text
    assert not gap_paths.manifest.exists()
