"""Agregace soukromých dokladů proti cestám a referenci v DuckDB."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mediparse.domain.assertion import STRENGTH, AssertionStatus
from mediparse.domain.extraction_entity import Entity
from mediparse.domain.extraction_errors import CueCount, ExpressionCount, PairEvidence
from mediparse.domain.extraction_scope import EntityClass
from mediparse.infrastructure.duckdb_method_slots import (
    method_union,
    method_views,
    methods_of,
)
from mediparse.infrastructure.duckdb_parquet import (
    SPILL_DIRECTORY,
    connect_views,
    duckdb_errors,
)

if TYPE_CHECKING:
    from collections.abc import Mapping
    from collections.abc import Set as AbstractSet
    from pathlib import Path


@dataclass(frozen=True)
class DuckDbExtractionErrors:
    """Tři agregační dotazy; identifikátory zpráv neopouštějí databázi."""

    evidence: Path
    slots: Mapping[str, Path]
    reference: Path

    def read(
        self, verified: Mapping[EntityClass, str], selected: AbstractSet[Entity]
    ) -> tuple[list[PairEvidence], list[ExpressionCount], list[CueCount]]:
        """Spojí doklady a hotové nálezy a vrátí pouze součty.

        Returns:
            Dvojice, výrazy a signály bez identifikátorů zpráv.
        """
        methods = tuple(self.slots)
        with (
            duckdb_errors("Rozbor chyb extrakce nelze spočítat"),
            closing(
                connect_views(
                    self.reference.parent / SPILL_DIRECTORY,
                    {
                        **method_views(self.slots),
                        "evidence": self.evidence,
                        "reference": self.reference,
                    },
                )
            ) as con,
        ):
            con.execute(
                "CREATE TEMP TABLE verified (entity_class VARCHAR, category VARCHAR)"
            )
            con.executemany(
                "INSERT INTO verified VALUES (?, ?)", list(verified.items())
            )
            con.execute("CREATE TEMP TABLE strength (status VARCHAR, rank INTEGER)")
            con.executemany(
                "INSERT INTO strength VALUES (?, ?)",
                [(s, i) for i, s in enumerate(STRENGTH)],
            )
            con.execute("""
                CREATE TEMP TABLE ranked AS
                SELECT e.*, s.rank, v.category AS verified_category
                FROM evidence e JOIN strength s USING (status)
                JOIN verified v USING (entity_class)
            """)
            # Interpoluje se pouze SQL složené z generovaných indexů pohledů a bitů.
            con.execute(f"""
                CREATE TEMP TABLE findings AS
                SELECT note_id, category, entity_class, entity, bit_or(bit) AS found,
                       bit_or(CASE WHEN status = 'affirmed' THEN bit ELSE 0 END) AS affirmed
                FROM ({method_union(methods)}) JOIN verified USING (category, entity_class)
                GROUP BY ALL
            """)  # ruff: ignore[hardcoded-sql-expression]
            con.execute("""
                CREATE TEMP TABLE coded AS
                SELECT r.*, v.category, true AS coded FROM reference r
                JOIN verified v USING (entity_class)
            """)
            pairs = con.execute("""
                WITH mentions AS (
                    SELECT note_id, verified_category AS category, entity_class, entity,
                           min(rank) AS strongest,
                           min(rank) FILTER (WHERE category = verified_category) AS here,
                           bool_or(category != verified_category AND rank <= 1) AS elsewhere,
                           bool_or(status = 'negated') AS negated
                    FROM ranked GROUP BY ALL
                ), pairs AS (
                    SELECT category, entity_class, entity, coalesce(found, 0) AS found,
                           coalesce(affirmed, 0) AS affirmed, coalesce(coded, false) AS coded,
                           strongest, here, coalesce(elsewhere, false) AS elsewhere,
                           coalesce(negated, false) AS negated
                    FROM mentions FULL JOIN coded USING (note_id, category, entity_class, entity)
                    FULL JOIN findings USING (note_id, category, entity_class, entity)
                )
                SELECT *, count(*) FROM pairs GROUP BY ALL
            """).fetchall()
            expressions = con.execute("""
                WITH terms AS (
                    SELECT DISTINCT note_id, category, entity_class, entity, expression
                    FROM ranked WHERE category = verified_category AND rank <= 1
                ), expressions AS (
                    SELECT *, count(*) OVER (PARTITION BY note_id, category, entity_class, entity) = 1 AS sole
                    FROM terms
                )
                SELECT category, entity_class, entity, expression, count(*),
                       count(*) FILTER (WHERE coded), count(*) FILTER (WHERE sole),
                       count(*) FILTER (WHERE sole AND coded)
                FROM expressions LEFT JOIN coded USING (note_id, category, entity_class, entity)
                GROUP BY ALL ORDER BY category, entity_class, entity, expression
            """).fetchall()
            cues = con.execute("""
                WITH strongest AS (
                    SELECT note_id, category, entity_class, entity, min(rank) AS rank
                    FROM ranked WHERE category = verified_category GROUP BY ALL
                ), affirmed AS (
                    SELECT category, entity_class, entity, count(*) AS pairs,
                           count(*) FILTER (WHERE coded) AS coded
                    FROM strongest LEFT JOIN coded USING (note_id, category, entity_class, entity)
                    WHERE rank = 0 GROUP BY ALL
                ), signals AS (
                    SELECT DISTINCT note_id, category, entity_class, entity, status, cue
                    FROM ranked JOIN strongest USING (note_id, category, entity_class, entity, rank)
                    WHERE rank > 0 AND cue IS NOT NULL AND category = verified_category
                ), counts AS (
                    SELECT category, entity_class, entity, status, cue, count(*) AS pairs,
                           count(*) FILTER (WHERE coded) AS coded
                    FROM signals LEFT JOIN coded USING (note_id, category, entity_class, entity)
                    GROUP BY ALL
                )
                SELECT c.*, coalesce(a.pairs, 0), coalesce(a.coded, 0)
                FROM counts c LEFT JOIN affirmed a USING (category, entity_class, entity)
                ORDER BY category, entity_class, entity, status, cue
            """).fetchall()
        expression_counts = []
        for category, cls, key, expression, *counts in expressions:
            entity = Entity(EntityClass(cls), key)
            expression_counts.append(
                ExpressionCount(
                    category, entity, expression, entity in selected, *counts
                )
            )
        cue_counts = []
        for category, cls, key, status, cue, *counts in cues:
            entity = Entity(EntityClass(cls), key)
            cue_counts.append(
                CueCount(
                    category,
                    entity,
                    AssertionStatus(status),
                    cue,
                    entity in selected,
                    *counts,
                )
            )
        return (
            [
                PairEvidence(
                    category,
                    Entity(EntityClass(cls), key),
                    methods_of(found, methods),
                    methods_of(affirmed, methods),
                    coded,
                    STRENGTH[strongest] if strongest is not None else None,
                    STRENGTH[here] if here is not None else None,
                    elsewhere,
                    negated,
                    count,
                )
                for category, cls, key, found, affirmed, coded, strongest, here, elsewhere, negated, count in pairs
            ],
            expression_counts,
            cue_counts,
        )
