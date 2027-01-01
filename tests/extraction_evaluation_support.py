"""Ruční tabulka dvojic pro evaluaci S78 a kontrakt s R."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Final

import pyarrow as pa
import pyarrow.parquet as pq

from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.extraction_entity import Entity
from mediparse.domain.extraction_evaluation import (
    CategoryAgreement,
    CodingEra,
    EntityAgreement,
    Overlap,
    PairCount,
    entity_agreements,
    method_overlaps,
    summarize_agreements,
)
from mediparse.domain.extraction_scope import EntityClass
from mediparse.domain.note_slots import SlotManifest
from mediparse.entrypoints.entity_extraction import run as extract
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.entrypoints.extraction_evaluation import ExtractionEvaluationPaths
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
from tests.text_table_gap_support import (
    REFERENCE,
    reference_manifest,
    repository_categories,
)

METHODS: Final = ("rules", "stanza-i2b2")
COPD: Final = Entity(EntityClass.DIAGNOSES, "copd")
SEPSIS: Final = Entity(EntityClass.DIAGNOSES, "sepsis")
PAIRS: Final = [
    PairCount(
        "diagnoses",
        COPD,
        CodingEra.ICD9,
        frozenset(METHODS),
        frozenset(METHODS),
        coded=True,
        pairs=6,
    ),
    PairCount(
        "diagnoses",
        COPD,
        CodingEra.ICD9,
        frozenset({"rules"}),
        frozenset(),
        coded=False,
        pairs=2,
    ),
    PairCount(
        "diagnoses",
        COPD,
        CodingEra.ICD10,
        frozenset(METHODS),
        frozenset({"rules"}),
        coded=True,
        pairs=1,
    ),
    PairCount(
        "diagnoses",
        COPD,
        CodingEra.ICD10,
        frozenset(),
        frozenset(),
        coded=True,
        pairs=3,
    ),
    PairCount(
        "diagnoses",
        COPD,
        CodingEra.OTHER,
        frozenset({"rules"}),
        frozenset({"rules"}),
        coded=False,
        pairs=1,
    ),
    PairCount(
        "diagnoses",
        SEPSIS,
        CodingEra.ICD10,
        frozenset(METHODS),
        frozenset(METHODS),
        coded=False,
        pairs=4,
    ),
]


def evaluation_tables() -> tuple[
    list[CategoryAgreement], list[EntityAgreement], list[Overlap]
]:
    """Doplní nulové diagnózy pětice a vrátí doménové tabulky kontraktu.

    Returns:
        Souhrny, entity a průniky ručního příkladu T3.
    """
    categories = repository_categories()
    candidates = {COPD, SEPSIS} | {
        Entity(EntityClass.DIAGNOSES, diagnosis) for diagnosis in Diagnosis
    }
    entities = entity_agreements(PAIRS, METHODS, candidates, categories, {COPD})
    return (
        summarize_agreements(entities),
        entities,
        method_overlaps(PAIRS, METHODS, categories, {COPD}),
    )


if TYPE_CHECKING:
    from pathlib import Path


def evaluation_inputs(root: Path) -> ExtractionEvaluationPaths:
    """Připraví konstruovanou kohortu, dvě cesty a referenci.

    Returns:
        Cesty se skutečnými otisky vstupů.
    """
    paths = replace(
        extraction_paths(root),
        slots=root / "rules.parquet",
        manifest=root / "rules.json",
    )
    NoteTextTable(paths.cohort).write(NOTES)
    assert extract(paths=paths, environ={}, revision=fixed_revision) is ExitCode.OK
    (root / "stanza-i2b2.parquet").write_bytes(paths.slots.read_bytes())
    slots = SlotManifest.model_validate_json(paths.manifest.read_text(encoding="utf-8"))
    JsonModelFile(root / "stanza-i2b2.json").write(
        slots.model_copy(update={"mentions_sha256": "0" * 64})
    )
    discharge = root / "discharge.parquet"
    diagnoses = root / "diagnoses_icd.parquet"
    pq.write_table(
        pa.table({
            "note_id": [f"synthetic-note-{key}" for key in "abcd"],
            "hadm_id": ["1", "2", "3", "4"],
        }),
        discharge,
    )
    pq.write_table(
        pa.table({
            "hadm_id": ["1", "2", "3", "4"],
            "icd_version": ["9", "9", "10", "10"],
        }),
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
    reference_file = root / "reference.json"
    JsonModelFile(reference_file).write(
        reference_manifest(
            slots,
            file_sha256(reference),
            sources={
                path.stem: verified_table_provenance(path)
                for path in (discharge, diagnoses)
            },
        )
    )
    out = root / "out"
    return ExtractionEvaluationPaths(
        methods=("rules", "stanza-i2b2"),
        slots=(root / "rules.parquet", root / "stanza-i2b2.parquet"),
        slots_manifests=(root / "rules.json", root / "stanza-i2b2.json"),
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
