"""Parquetové kontrakty veřejných metrik a průniků extrakce."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Final

import pyarrow as pa

from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.extraction_scope import EntityClass
from mediparse.infrastructure.file_digest import file_sha256
from mediparse.infrastructure.parquet_file import write_rows

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from mediparse.domain.extraction_evaluation import (
        Agreement,
        CategoryAgreement,
        EntityAgreement,
        Overlap,
    )

_COUNTS: Final = [
    *(
        pa.field(name, pa.int64(), nullable=False)
        for name in ("text", "reference", "both")
    ),
    *(
        pa.field(name, pa.float64(), nullable=True)
        for name in ("precision", "recall", "f1")
    ),
]
_DIMENSIONS: Final = [
    pa.field("method", pa.string(), nullable=False),
    pa.field("statuses", pa.string(), nullable=False),
    pa.field("era", pa.string(), nullable=True),
]
SUMMARY_SCHEMA: Final = pa.schema([
    *_DIMENSIONS,
    pa.field("scope", pa.string(), nullable=False),
    pa.field("category", pa.string(), nullable=False),
    *_COUNTS,
])
ENTITIES_SCHEMA: Final = pa.schema([
    *_DIMENSIONS,
    *(
        pa.field(name, pa.string(), nullable=False)
        for name in ("category", "entity_class", "entity")
    ),
    *(
        pa.field(name, pa.bool_(), nullable=False)
        for name in ("selected", "classified")
    ),
    *_COUNTS,
])
OVERLAPS_SCHEMA: Final = pa.schema([
    *(
        pa.field(name, pa.string(), nullable=False)
        for name in ("scope", "category", "methods")
    ),
    pa.field("coded", pa.bool_(), nullable=True),
    pa.field("pairs", pa.int64(), nullable=False),
])


def _metrics(agreement: Agreement) -> dict[str, int | float | None]:
    return {
        "text": agreement.text,
        "reference": agreement.table,
        "both": agreement.both,
        "precision": agreement.precision,
        "recall": agreement.recall,
        "f1": agreement.f1,
    }


@dataclass(frozen=True)
class ParquetExtractionSummary:
    """Souhrnné počty a metriky kategorií."""

    path: Path

    def write(self, rows: Sequence[CategoryAgreement]) -> str:
        """Zapíše kontrakt a vrátí otisk souboru.

        Returns:
            SHA-256 zapsané tabulky.
        """
        write_rows(
            self.path,
            (
                {
                    "method": row.method,
                    "statuses": row.statuses,
                    "era": row.era,
                    "scope": row.scope,
                    "category": row.category,
                    **_metrics(row.agreement),
                }
                for row in rows
            ),
            SUMMARY_SCHEMA,
        )
        return file_sha256(self.path)


@dataclass(frozen=True)
class ParquetExtractionEntities:
    """Počty a metriky všech kandidátů včetně nul."""

    path: Path

    def write(self, rows: Sequence[EntityAgreement]) -> str:
        """Zapíše kontrakt a vrátí otisk souboru.

        Returns:
            SHA-256 zapsané tabulky.
        """
        write_rows(
            self.path,
            (
                {
                    "method": row.method,
                    "statuses": row.statuses,
                    "era": row.era,
                    "category": row.category,
                    "entity_class": row.entity.entity_class,
                    "entity": row.entity.key,
                    "selected": row.selected,
                    "classified": row.entity.entity_class is EntityClass.DIAGNOSES
                    and row.entity.key in Diagnosis,
                    **_metrics(row.agreement),
                }
                for row in rows
            ),
            ENTITIES_SCHEMA,
        )
        return file_sha256(self.path)


@dataclass(frozen=True)
class ParquetExtractionOverlaps:
    """Disjunktní skupiny průniků cest a reference."""

    path: Path

    def write(self, rows: Sequence[Overlap]) -> str:
        """Zapíše kontrakt a vrátí otisk souboru.

        Returns:
            SHA-256 zapsané tabulky.
        """
        write_rows(
            self.path,
            (asdict(row) | {"methods": "+".join(row.methods)} for row in rows),
            OVERLAPS_SCHEMA,
        )
        return file_sha256(self.path)
