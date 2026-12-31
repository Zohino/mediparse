"""Proudový zápis soukromých i zveřejnitelných četností výrazů."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import batched
from typing import TYPE_CHECKING

import pyarrow as pa

from mediparse.domain.inputs import InvalidInputError
from mediparse.infrastructure.file_digest import file_sha256
from mediparse.infrastructure.parquet_file import write_batches

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator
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
        try:
            write_batches(self.path, _batches(rows), SCHEMA)
        except (OSError, ValueError, pa.ArrowException, InvalidInputError) as error:
            msg = f"Tabulku výrazů nelze zapsat: {type(error).__name__}."
            raise InvalidInputError(msg) from None
        return file_sha256(self.path)


def _batches(rows: Iterable[ExpressionFrequency]) -> Iterator[pa.RecordBatch]:
    for batch in batched(rows, 2000, strict=False):
        yield pa.RecordBatch.from_pylist(
            [row._asdict() for row in batch], schema=SCHEMA
        )
