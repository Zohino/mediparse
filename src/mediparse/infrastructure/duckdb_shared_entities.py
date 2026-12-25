"""Agregované průniky entit zpráv a strukturované reference v DuckDB."""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mediparse.domain.assertion import AssertionStatus
from mediparse.domain.extraction_entity import Entity
from mediparse.domain.extraction_scope import EntityClass
from mediparse.domain.text_table_gap import SharedCounts, TextCounts
from mediparse.infrastructure.duckdb_parquet import (
    SPILL_DIRECTORY,
    connect_views,
    duckdb_errors,
)

if TYPE_CHECKING:
    from pathlib import Path


@dataclass(frozen=True)
class DuckDbSharedEntities:
    """Dva pohledy nad hotovými tabulkami, bez přístupu k textům."""

    slots: Path
    reference: Path

    def read(self) -> SharedCounts:
        """Spočte průniky a deduplikuje entity přes kategorie celé zprávy.

        Returns:
            Jen agregované počty podle entit, kategorií a stavů.
        """
        with (
            duckdb_errors("Nesoulad textu a tabulky nelze spočítat"),
            closing(
                connect_views(
                    self.slots.parent / SPILL_DIRECTORY,
                    {"slots": self.slots, "reference": self.reference},
                )
            ) as con,
        ):
            return SharedCounts(
                by_category={
                    (
                        category,
                        Entity(EntityClass(cls), key),
                        AssertionStatus(status),
                    ): count
                    for category, cls, key, status, count in con.execute(
                        "SELECT category, entity_class, entity, status, count(*) "
                        "FROM slots SEMI JOIN reference USING (note_id, entity_class, entity) "
                        "GROUP BY ALL"
                    ).fetchall()
                },
                whole_note={
                    Entity(EntityClass(cls), key): TextCounts(text=text, both=both)
                    for cls, key, text, both in con.execute(
                        "SELECT s.entity_class, s.entity, count(DISTINCT s.note_id), "
                        "count(DISTINCT r.note_id) FROM slots s LEFT JOIN reference r "
                        "USING (note_id, entity_class, entity) GROUP BY ALL"
                    ).fetchall()
                },
            )
