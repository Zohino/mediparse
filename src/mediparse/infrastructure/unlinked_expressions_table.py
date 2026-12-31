"""Proudový zápis soukromých i zveřejnitelných četností výrazů."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import pyarrow as pa

from mediparse.infrastructure.file_digest import file_sha256
from mediparse.infrastructure.parquet_file import write_row_batches

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

    from mediparse.domain.unlinked_expressions import ExpressionFrequency

SCHEMA = pa.schema([
    pa.field("mention_type", pa.string(), nullable=False),
    pa.field("expression", pa.string(), nullable=False),
    pa.field("notes", pa.int64(), nullable=False),
    pa.field("mentions", pa.int64(), nullable=False),
])


@dataclass(frozen=True)
class ParquetUnlinkedExpressions:
    """Dávkový zápis četností s otiskem hotové tabulky."""

    path: Path

    def write(self, rows: Iterable[ExpressionFrequency]) -> str:
        """Zapíše i prázdný proud a skryje text při chybě konverze.

        Returns:
            SHA-256 hotové tabulky.

        Raises:
            InvalidInputError: Tabulku nelze zapsat.
        """
        write_row_batches(
            self.path, (row._asdict() for row in rows), SCHEMA, subject="Tabulku výrazů"
        )
        return file_sha256(self.path)
