"""Metriky a průniky proti ručně sečtené tabulce S78."""

from pathlib import Path

import pyarrow.parquet as pq
import pytest

from mediparse.domain.extraction_entity import Entity
from mediparse.domain.extraction_evaluation import (
    CodingEra,
    PairCount,
    StatusScope,
    entity_agreements,
    method_overlaps,
    summarize_agreements,
)
from mediparse.domain.extraction_scope import EntityClass, EntityScope
from mediparse.infrastructure.extraction_evaluation_table import (
    ENTITIES_SCHEMA,
    OVERLAPS_SCHEMA,
    SUMMARY_SCHEMA,
    ParquetExtractionEntities,
    ParquetExtractionOverlaps,
    ParquetExtractionSummary,
)
from tests.extraction_evaluation_support import (
    COPD,
    METHODS,
    PAIRS,
    evaluation_tables,
)
from tests.text_table_gap_support import repository_categories

CONTRACTS = Path(__file__).parent / "fixtures/contracts"


def test_agreement_matches_hand_table() -> None:
    """Součty a zlomky odpovídají nezávislému orákulu T3."""
    categories = repository_categories()
    entities = entity_agreements(
        PAIRS,
        METHODS,
        [Entity(EntityClass.SYMPTOMS, "R05")],
        categories,
        {COPD},
    )
    summary = summarize_agreements(entities)
    expected = [
        ("rules", "counted", None, "selected", (10, 10, 7, 7 / 10, 7 / 10, 7 / 10)),
        ("rules", "counted", None, "candidates", (14, 10, 7, 1 / 2, 7 / 10, 7 / 12)),
        ("rules", "affirmed", None, "selected", (8, 10, 7, 7 / 8, 7 / 10, 7 / 9)),
        ("rules", "counted", "icd9", "selected", (8, 6, 6, 3 / 4, 1, 6 / 7)),
        ("rules", "counted", "icd10", "selected", (1, 4, 1, 1, 1 / 4, 2 / 5)),
        ("stanza-i2b2", "counted", None, "selected", (7, 10, 7, 1, 7 / 10, 14 / 17)),
        ("stanza-i2b2", "affirmed", None, "selected", (6, 10, 6, 1, 3 / 5, 3 / 4)),
    ]
    for method, statuses, era, scope, values in expected:
        row = next(
            row
            for row in summary
            if (
                row.method == method
                and row.statuses == StatusScope(statuses)
                and row.era == (CodingEra(era) if era else None)
                and row.scope == EntityScope(scope)
                and row.category == "diagnoses"
            )
        )
        a = row.agreement
        assert (a.text, a.table, a.both, a.precision, a.recall, a.f1) == pytest.approx(
            values
        )
    empty = next(row.agreement for row in summary if row.category == "symptoms")
    assert (empty.precision, empty.recall, empty.f1) == (None, None, None)
    overlaps = method_overlaps(
        [
            *PAIRS,
            PairCount(
                "allergies",
                Entity(EntityClass.DRUGS, "aspirin"),
                CodingEra.ICD9,
                frozenset({"rules"}),
                frozenset({"rules"}),
                coded=False,
                pairs=5,
            ),
        ],
        METHODS,
        categories,
        {COPD},
    )
    for scope, expected in (
        (
            EntityScope.SELECTED,
            {
                ("diagnoses", METHODS, True): 7,
                ("diagnoses", ("rules",), False): 3,
                ("diagnoses", (), True): 3,
                ("allergies", ("rules",), None): 5,
            },
        ),
        (
            EntityScope.CANDIDATES,
            {
                ("diagnoses", METHODS, True): 7,
                ("diagnoses", ("rules",), False): 3,
                ("diagnoses", (), True): 3,
                ("diagnoses", METHODS, False): 4,
                ("allergies", ("rules",), None): 5,
            },
        ),
    ):
        assert {
            (row.category, row.methods, row.coded): row.pairs
            for row in overlaps
            if row.scope == scope
        } == expected


def test_contract_fixtures_match_writers(tmp_path: Path) -> None:
    """Tři fixtury pro R jsou přesným výstupem zapisovačů nad T3."""
    summary, entities, overlaps = evaluation_tables()
    ParquetExtractionSummary(tmp_path / "extraction_summary.parquet").write(summary)
    ParquetExtractionEntities(tmp_path / "extraction_entities.parquet").write(entities)
    ParquetExtractionOverlaps(tmp_path / "extraction_overlaps.parquet").write(overlaps)
    for name, schema in (
        ("summary", SUMMARY_SCHEMA),
        ("entities", ENTITIES_SCHEMA),
        ("overlaps", OVERLAPS_SCHEMA),
    ):
        path = tmp_path / f"extraction_{name}.parquet"
        assert path.read_bytes() == (CONTRACTS / path.name).read_bytes()
        assert pq.read_schema(path) == schema


def test_overlap_order_is_independent_of_pairs() -> None:
    """Pořadí zdrojových agregátů nemění pořadí veřejných průniků."""
    categories = repository_categories()
    assert method_overlaps(PAIRS[::-1], METHODS, categories, {COPD}) == method_overlaps(
        PAIRS, METHODS, categories, {COPD}
    )
