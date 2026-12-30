"""Spojení konstruovaných tabulek podle ručního orákula S78."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.parquet as pq

from mediparse.domain.assertion import AssertionStatus
from mediparse.domain.extraction_entity import Entity
from mediparse.domain.extraction_evaluation import CodingEra, PairCount
from mediparse.domain.extraction_scope import EntityClass
from mediparse.domain.note_slots import NoteSlot
from mediparse.infrastructure.duckdb_extracted_pairs import DuckDbExtractedPairs
from mediparse.infrastructure.duckdb_reference import SCHEMA
from mediparse.infrastructure.note_slots_table import ParquetNoteSlots
from tests.extraction_evaluation_support import COPD
from tests.text_table_gap_support import repository_categories

if TYPE_CHECKING:
    from pathlib import Path


def test_pairs_of_constructed_tables(tmp_path: Path) -> None:
    """Dvojí verze kódu a oddělené kategorie zachovají pět ručních skupin."""
    diabetes = Entity(EntityClass.DIAGNOSES, "diabetes")
    slots = {name: tmp_path / f"{name}.parquet" for name in ("rules", "stanza")}
    for method, values in (
        (
            "rules",
            [
                ("a", COPD, "affirmed"),
                ("a", diabetes, "uncertain"),
                ("b", COPD, "affirmed"),
            ],
        ),
        ("stanza", [("a", COPD, "uncertain"), ("b", COPD, "affirmed")]),
    ):
        ParquetNoteSlots(slots[method]).write([
            NoteSlot(note, "diagnoses", entity, AssertionStatus(status), selected=True)
            for note, entity, status in values
        ])
    reference = tmp_path / "reference.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {"note_id": note, "entity_class": "diagnoses", "entity": key}
                for note, key in [("a", "copd"), ("b", "diabetes"), ("c", "copd")]
            ],
            schema=SCHEMA,
        ),
        reference,
    )
    discharge = tmp_path / "discharge.parquet"
    diagnoses = tmp_path / "diagnoses.parquet"
    pq.write_table(
        pa.table({"note_id": ["a", "b", "c"], "hadm_id": ["1", "2", "3"]}), discharge
    )
    pq.write_table(
        pa.table({
            "hadm_id": ["1", "1", "2", "2", "3"],
            "icd_version": ["9", "9", "9", "10", "10"],
        }),
        diagnoses,
    )
    reader = DuckDbExtractedPairs(slots, reference, discharge, diagnoses)
    verified = repository_categories().verified
    both = frozenset(slots)
    rules = frozenset({"rules"})
    empty = frozenset()
    assert set(reader.read(verified)) == {
        PairCount("diagnoses", COPD, CodingEra.ICD9, both, rules, coded=True, pairs=1),
        PairCount(
            "diagnoses", diabetes, CodingEra.ICD9, rules, empty, coded=False, pairs=1
        ),
        PairCount("diagnoses", COPD, CodingEra.OTHER, both, both, coded=False, pairs=1),
        PairCount(
            "diagnoses", diabetes, CodingEra.OTHER, empty, empty, coded=True, pairs=1
        ),
        PairCount(
            "diagnoses", COPD, CodingEra.ICD10, empty, empty, coded=True, pairs=1
        ),
    }
    drug = Entity(EntityClass.DRUGS, "aspirin")
    ParquetNoteSlots(slots["rules"]).write([
        NoteSlot("a", "allergies", drug, AssertionStatus.AFFIRMED, selected=True)
    ])
    ParquetNoteSlots(slots["stanza"]).write([])
    pq.write_table(
        pa.Table.from_pylist(
            [{"note_id": "a", "entity_class": "drugs", "entity": "aspirin"}],
            schema=SCHEMA,
        ),
        reference,
    )
    assert set(reader.read(verified)) == {
        PairCount(
            "allergies", drug, CodingEra.ICD9, rules, rules, coded=False, pairs=1
        ),
        PairCount(
            "hospital_medications",
            drug,
            CodingEra.ICD9,
            empty,
            empty,
            coded=True,
            pairs=1,
        ),
    }
