"""Veřejné parquetové kontrakty rozboru chyb extrakce."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Final

import pyarrow as pa

from mediparse.infrastructure.file_digest import file_sha256
from mediparse.infrastructure.parquet_file import write_rows

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from mediparse.domain.extraction_errors import CueCount, ErrorCount, ExpressionCount

_DIMENSIONS: Final = [
    *(
        pa.field(name, pa.string(), nullable=False)
        for name in ("category", "entity_class", "entity")
    ),
]

ERRORS_SCHEMA: Final = pa.schema([
    *_DIMENSIONS,
    pa.field("method", pa.string(), nullable=False),
    pa.field("outcome", pa.string(), nullable=False),
    pa.field("cause", pa.string(), nullable=False),
    pa.field("selected", pa.bool_(), nullable=False),
    pa.field("layer", pa.string(), nullable=True),
    pa.field("pairs", pa.int64(), nullable=False),
])

EXPRESSIONS_SCHEMA: Final = pa.schema([
    *_DIMENSIONS,
    pa.field("expression", pa.string(), nullable=False),
    pa.field("selected", pa.bool_(), nullable=False),
    pa.field("pairs", pa.int64(), nullable=False),
    pa.field("coded", pa.int64(), nullable=False),
    pa.field("sole_pairs", pa.int64(), nullable=False),
    pa.field("sole_coded", pa.int64(), nullable=False),
])

CUES_SCHEMA: Final = pa.schema([
    *_DIMENSIONS,
    pa.field("status", pa.string(), nullable=False),
    pa.field("cue", pa.string(), nullable=False),
    pa.field("selected", pa.bool_(), nullable=False),
    pa.field("pairs", pa.int64(), nullable=False),
    pa.field("coded", pa.int64(), nullable=False),
    pa.field("affirmed_pairs", pa.int64(), nullable=False),
    pa.field("affirmed_coded", pa.int64(), nullable=False),
])


@dataclass(frozen=True)
class ParquetExtractionErrors:
    """Zápis veřejných součtů errors s otiskem."""

    path: Path

    def write(self, rows: Sequence[ErrorCount]) -> str:
        """Zapíše kontrakt a vrátí otisk souboru.

        Returns:
            SHA-256 zapsané tabulky.
        """
        write_rows(
            self.path,
            (
                asdict(row)
                | {"entity_class": row.entity.entity_class, "entity": row.entity.key}
                | {"layer": row.cause.layer}
                for row in rows
            ),
            ERRORS_SCHEMA,
        )
        return file_sha256(self.path)


@dataclass(frozen=True)
class ParquetErrorExpressions:
    """Zápis veřejných součtů expressions s otiskem."""

    path: Path

    def write(self, rows: Sequence[ExpressionCount]) -> str:
        """Zapíše kontrakt a vrátí otisk souboru.

        Returns:
            SHA-256 zapsané tabulky.
        """
        write_rows(
            self.path,
            (
                asdict(row)
                | {"entity_class": row.entity.entity_class, "entity": row.entity.key}
                for row in rows
            ),
            EXPRESSIONS_SCHEMA,
        )
        return file_sha256(self.path)


@dataclass(frozen=True)
class ParquetErrorCues:
    """Zápis veřejných součtů cues s otiskem."""

    path: Path

    def write(self, rows: Sequence[CueCount]) -> str:
        """Zapíše kontrakt a vrátí otisk souboru.

        Returns:
            SHA-256 zapsané tabulky.
        """
        write_rows(
            self.path,
            (
                asdict(row)
                | {"entity_class": row.entity.entity_class, "entity": row.entity.key}
                for row in rows
            ),
            CUES_SCHEMA,
        )
        return file_sha256(self.path)
