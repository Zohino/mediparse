"""Ruční počty opakovaných dvojic, výrazů a signálů S85."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.parquet as pq

from mediparse.domain.assertion import AssertionStatus
from mediparse.domain.note_slots import MentionEvidence, NoteSlot
from mediparse.infrastructure.duckdb_extraction_errors import DuckDbExtractionErrors
from mediparse.infrastructure.duckdb_reference import SCHEMA
from mediparse.infrastructure.mention_evidence_table import ParquetMentionEvidence
from mediparse.infrastructure.note_slots_table import ParquetNoteSlots
from tests.extraction_evaluation_support import COPD

if TYPE_CHECKING:
    from pathlib import Path


def test_repeated_pairs_expressions_and_cues(tmp_path: Path) -> None:
    """Sole počty a signály rozlišují počet dokladů od počtu dvojic."""
    evidence = tmp_path / "evidence.parquet"
    ParquetMentionEvidence(evidence).write([
        MentionEvidence(
            note, "diagnoses", COPD, AssertionStatus(status), cue, expression, 1, start
        )
        for start, (note, status, cue, expression) in enumerate([
            ("n1", "affirmed", None, "a"),
            ("n1", "affirmed", None, "b"),
            ("n2", "affirmed", None, "a"),
            ("n5", "affirmed", None, "a"),
            ("n3", "negated", "no", "a"),
            ("n3", "negated", "no", "b"),
            ("n3", "negated", "denies", "b"),
        ])
    ])
    slots = tmp_path / "rules.parquet"
    ParquetNoteSlots(slots).write([
        NoteSlot(note, "diagnoses", COPD, AssertionStatus.AFFIRMED, selected=True)
        for note in ("n1", "n2", "n5")
    ])
    reference = tmp_path / "reference.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {"note_id": note, "entity_class": "diagnoses", "entity": "copd"}
                for note in ("n1", "n3", "n4")
            ],
            schema=SCHEMA,
        ),
        reference,
    )
    pairs, expressions, cues = DuckDbExtractionErrors(
        evidence, {"rules": slots}, reference
    ).read({COPD.entity_class: "diagnoses"}, {COPD})
    assert {
        (row.expression, row.pairs, row.coded, row.sole_pairs, row.sole_coded)
        for row in expressions
    } == {("a", 3, 1, 2, 0), ("b", 1, 1, 0, 0)}
    assert {
        (row.cue, row.pairs, row.coded, row.affirmed_pairs, row.affirmed_coded)
        for row in cues
    } == {("no", 1, 1, 3, 1), ("denies", 1, 1, 3, 1)}
    assert [row.pairs for row in pairs if row.found == {"rules"} and not row.coded] == [
        2
    ]
