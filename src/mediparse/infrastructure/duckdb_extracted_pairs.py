"""Agregované dvojice extrakčních cest a reference v DuckDB."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mediparse.domain.extraction_entity import Entity
from mediparse.domain.extraction_evaluation import CodingEra, PairCount
from mediparse.domain.extraction_scope import EntityClass
from mediparse.infrastructure.duckdb_method_slots import (
    method_views,
    methods_of,
    prepare_method_tables,
)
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

    def read(self, verified: Mapping[EntityClass, str]) -> list[PairCount]:
        """Spojí dvojice po kategoriích a ven předá jen součty.

        Returns:
            Počty bez textů a identifikátorů zpráv.
        """
        methods = tuple(self.slots)
        views = method_views(self.slots)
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
            prepare_method_tables(con, methods, verified)
            rows = con.execute("""
                WITH eras AS (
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
            """).fetchall()
        return [
            PairCount(
                category,
                Entity(EntityClass(cls), entity),
                CodingEra(era),
                methods_of(found, methods),
                methods_of(affirmed, methods),
                coded,
                count,
            )
            for category, cls, entity, era, found, affirmed, coded, count in rows
        ]
