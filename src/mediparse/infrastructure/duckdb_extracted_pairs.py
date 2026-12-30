"""Agregované dvojice extrakčních cest a reference v DuckDB."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mediparse.domain.extraction_entity import Entity
from mediparse.domain.extraction_evaluation import CodingEra, PairCount
from mediparse.domain.extraction_scope import EntityClass
from mediparse.infrastructure.duckdb_parquet import (
    SPILL_DIRECTORY,
    connect_views,
    duckdb_errors,
)

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path


@dataclass(frozen=True)
class DuckDbExtractedPairs:
    """Jeden dotaz nad hotovými nálezy, referencí a verzemi kódů."""

    slots: Mapping[str, Path]
    reference: Path
    discharge: Path
    diagnoses: Path
    verified: Mapping[EntityClass, str]

    def read(self) -> list[PairCount]:
        """Spojí dvojice po kategoriích a ven předá jen součty.

        Returns:
            Počty bez textů a identifikátorů zpráv.
        """
        methods = tuple(self.slots)
        views = {f"slots_{i}": self.slots[method] for i, method in enumerate(methods)}
        # SQL obsahuje jen zde generované číselné bity a názvy pohledů, nikdy vstupní hodnoty.
        union = " UNION ALL ".join(
            f"SELECT note_id, category, entity_class, entity, status, {1 << i}::UBIGINT AS bit "  # ruff: ignore[hardcoded-sql-expression]
            f"FROM slots_{i}"
            for i in range(len(methods))
        )
        with (
            duckdb_errors("Evaluaci extrakce nelze spočítat"),
            closing(
                connect_views(
                    self.reference.parent / SPILL_DIRECTORY,
                    {
                        **views,
                        "reference": self.reference,
                        "discharge": self.discharge,
                        "diagnoses": self.diagnoses,
                    },
                )
            ) as con,
        ):
            con.execute(
                "CREATE TEMP TABLE verified (entity_class VARCHAR, category VARCHAR)"
            )
            con.executemany(
                "INSERT INTO verified VALUES (?, ?)", list(self.verified.items())
            )
            rows = con.execute(f"""
                WITH findings AS (
                    SELECT note_id, category, entity_class, entity, bit_or(bit) AS found,
                           bit_or(CASE WHEN status = 'affirmed' THEN bit ELSE 0 END) AS affirmed
                    FROM ({union}) GROUP BY ALL
                ), coded AS (
                    SELECT r.note_id, v.category, r.entity_class, r.entity, true AS coded
                    FROM reference r JOIN verified v USING (entity_class)
                ), eras AS (
                    SELECT d.note_id,
                        CASE WHEN min(icd_version) = max(icd_version) AND min(icd_version) = 9
                             THEN 'icd9'
                             WHEN min(icd_version) = max(icd_version) AND min(icd_version) = 10
                             THEN 'icd10' ELSE 'other' END AS era
                    FROM (SELECT note_id, hadm_id FROM discharge) d
                    LEFT JOIN diagnoses USING (hadm_id) GROUP BY d.note_id
                ), pairs AS (
                    SELECT note_id, category, entity_class, entity,
                           coalesce(found, 0) AS found, coalesce(affirmed, 0) AS affirmed,
                           coalesce(coded, false) AS coded
                    FROM findings FULL JOIN coded USING (note_id, category, entity_class, entity)
                )
                SELECT category, entity_class, entity, coalesce(era, 'other'),
                       found, affirmed, coded, count(*)
                FROM pairs LEFT JOIN eras USING (note_id) GROUP BY ALL
            """).fetchall()  # ruff: ignore[hardcoded-sql-expression]
        return [
            PairCount(
                category,
                Entity(EntityClass(cls), entity),
                CodingEra(era),
                self._methods(found, methods),
                self._methods(affirmed, methods),
                coded,
                count,
            )
            for category, cls, entity, era, found, affirmed, coded, count in rows
        ]

    @staticmethod
    def _methods(bits: int, methods: tuple[str, ...]) -> frozenset[str]:
        return frozenset(method for i, method in enumerate(methods) if bits & (1 << i))
