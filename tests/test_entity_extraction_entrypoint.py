"""Extrakce konstruované kohorty s ručním orákulem S76."""

from __future__ import annotations

import hashlib
import json
import logging
from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.parquet as pq

from mediparse.entrypoints.entity_extraction import run
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.infrastructure.note_texts_parquet import NoteTextTable
from tests.note_slots_support import NOTES, SLOTS, extraction_paths
from tests.support import fixed_revision

if TYPE_CHECKING:
    from pathlib import Path

    import pytest


def test_extraction_of_cohort(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Tabulka i nulové součty a otisky souhlasí s orákulem T3."""
    paths = extraction_paths(tmp_path)
    NoteTextTable(paths.cohort).write(NOTES)
    with caplog.at_level(logging.INFO):
        assert run(paths=paths, environ={}, revision=fixed_revision) is ExitCode.OK
    table = pq.read_table(paths.slots)
    assert table.schema == pa.schema([
        pa.field("note_id", pa.string(), nullable=False),
        pa.field("category", pa.string(), nullable=False),
        pa.field("entity_class", pa.string(), nullable=False),
        pa.field("entity", pa.string(), nullable=False),
        pa.field("status", pa.string(), nullable=False),
        pa.field("selected", pa.bool_(), nullable=False),
    ])
    assert [tuple(row.values()) for row in table.to_pylist()] == SLOTS
    manifest = json.loads(paths.manifest.read_text(encoding="utf-8"))
    assert list(manifest["counts"]) == sorted(manifest["counts"])
    assert list(manifest["counts"]["diagnoses"]) == sorted(
        manifest["counts"]["diagnoses"]
    )
    assert manifest["notes"] == 4
    assert manifest["counts"]["diagnoses"]["copd"] == {"affirmed": 2, "uncertain": 1}
    assert manifest["counts"]["diagnoses"]["pneumonia"] == {
        "affirmed": 0,
        "uncertain": 0,
    }
    assert {key: len(entities) for key, entities in manifest["counts"].items()} == {
        "diagnoses": 131,
        "symptoms": 28,
        "procedures": 36,
        "health_factors": 16,
        "allergies": 225,
        "home_medications": 225,
        "hospital_medications": 225,
    }
    for key in ("slots", "cohort"):
        assert (
            manifest[key + "_sha256"]
            == hashlib.sha256(getattr(paths, key).read_bytes()).hexdigest()
        )
    assert manifest["configs_sha256"] == {
        key: hashlib.sha256(getattr(paths, key).read_bytes()).hexdigest()
        for key in (
            "terms",
            "candidates",
            "lexicon",
            "categories",
            "selection",
            "assertion",
        )
    }
    assert manifest["environment"]["source"] == fixed_revision().model_dump(mode="json")
    assert "4 zpráv, 12 záznamů entit" in caplog.text
    assert "synthetic-note-" not in caplog.text
    assert "Patient with diabetes" not in caplog.text
