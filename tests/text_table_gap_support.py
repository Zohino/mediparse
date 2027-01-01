"""Konstruovaná kohorta a ruční orákulum nesouladu S80."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Final

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from mediparse.domain.extraction_reference import ReferenceManifest
from mediparse.domain.extraction_scope import EntityClass, EntityScope
from mediparse.domain.note_slots import SlotManifest
from mediparse.entrypoints.entity_extraction import run as extract
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.entrypoints.extraction_evaluation import ExtractionEvaluationPaths
from mediparse.infrastructure.duckdb_reference import SCHEMA
from mediparse.infrastructure.extraction_config import load_extraction_categories
from mediparse.infrastructure.file_digest import file_sha256
from mediparse.infrastructure.gazetteer_file import load_gazetteer
from mediparse.infrastructure.json_file import JsonModelFile
from mediparse.infrastructure.note_texts_parquet import NoteTextTable
from mediparse.infrastructure.section_lexicon_config import load_section_lexicon
from mediparse.infrastructure.table_provenance import (
    verified_table_provenance,
    write_table_provenance,
)
from tests.note_slots_support import NOTES, extraction_paths
from tests.support import (
    REPOSITORY_DIAGNOSIS_CANDIDATES,
    REPOSITORY_EXTRACTION_CATEGORIES,
    REPOSITORY_EXTRACTION_TERMS,
    REPOSITORY_SECTION_HEADERS,
    fixed_revision,
)

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from mediparse.domain.extraction_scope import ExtractionCategories
    from mediparse.domain.mimic_table import TableProvenance
    from mediparse.domain.text_table_gap import GapSummary

REFERENCE: Final = [
    ("synthetic-note-a", "drugs", "aspirin"),
    ("synthetic-note-a", "drugs", "heparin"),
    ("synthetic-note-a", "diagnoses", "diabetes"),
    ("synthetic-note-a", "procedures", "216"),
    ("synthetic-note-b", "diagnoses", "pneumonia"),
    ("synthetic-note-c", "diagnoses", "copd"),
    ("synthetic-note-d", "drugs", "aspirin"),
]


def repository_categories() -> ExtractionCategories:
    """Načte kategorie s kontextem lexikonu repa.

    Returns:
        Validované kategorie.
    """
    return load_extraction_categories(
        REPOSITORY_EXTRACTION_CATEGORIES,
        load_section_lexicon(REPOSITORY_SECTION_HEADERS),
    )


def reference_manifest(
    slots: SlotManifest,
    digest: str,
    *,
    sources: Mapping[str, TableProvenance] | None = None,
) -> ReferenceManifest:
    """Sestaví referenci s nulami u všech kandidátů a skutečnou provenancí.

    Returns:
        Manifest čtyř konstruovaných zpráv.
    """
    counts = {}
    for entity in load_gazetteer(
        REPOSITORY_EXTRACTION_TERMS, REPOSITORY_DIAGNOSIS_CANDIDATES
    ).entities:
        counts.setdefault(entity.entity_class, {})[entity.key] = sum(
            cls == entity.entity_class and key == entity.key
            for _, cls, key in REFERENCE
        )
    return ReferenceManifest(
        reference_sha256=digest,
        cohort_sha256=slots.cohort_sha256,
        terms_sha256=slots.configs_sha256["terms"],
        candidates_sha256=slots.configs_sha256["candidates"],
        icd_sha256={},
        sources=dict(sources or {}),
        environment=slots.environment,
        notes=4,
        counts=counts,
        invalid_codes={},
    )


def assert_summary(summary: dict[EntityScope, GapSummary]) -> None:
    """Porovná oba rozsahy se zlomky ručního orákula briefu."""
    candidates = {
        "diagnoses": (6, 3, 2, 4 / 6, 1 / 3),
        "hospital_medications": (2, 3, 1, 1 / 2, 2 / 3),
        "home_medications": (2, None, 1, 1 / 2, None),
        "allergies": (1, None, 1, 0, None),
        "procedures": (1, 1, 1, 0, 0),
        "symptoms": (0, 0, 0, None, None),
        "health_factors": (0, 0, 0, None, None),
    }
    selected = candidates | {
        "diagnoses": (5, 3, 2, 3 / 5, 1 / 3),
        "hospital_medications": (1, 3, 1, 0, 2 / 3),
    }
    for scope, rows, drugs in (
        ("candidates", candidates, (3, 3, 2, 1 / 3, 1 / 3)),
        ("selected", selected, (2, 3, 2, 0, 1 / 3)),
    ):
        actual = summary[EntityScope(scope)]
        assert set(actual.categories) == rows.keys()
        for name, expected in rows.items():
            assert tuple(
                actual.categories[name].model_dump().values()
            ) == pytest.approx(expected)
        assert set(actual.whole_note) == {
            "diagnoses",
            "symptoms",
            "procedures",
            "health_factors",
            "drugs",
        }
        assert tuple(
            actual.whole_note[EntityClass.DRUGS].model_dump().values()
        ) == pytest.approx(drugs)
        for cls in ("diagnoses", "symptoms", "procedures", "health_factors"):
            assert actual.whole_note[EntityClass(cls)] == actual.categories[cls]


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
