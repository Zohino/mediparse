"""Pevné kontrakty veřejných počtů a soukromých odkazů na chyby."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Final

import pyarrow as pa

from mediparse.infrastructure.metrics_table import RUN_DIGESTS
from mediparse.infrastructure.parquet_file import write_rows

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from mediparse.domain.assertion import AssertionStatus
    from mediparse.domain.classification_errors import (
        MentionCount,
        Misclassification,
        VariantCount,
    )

MENTION_ERRORS_SCHEMA: Final = pa.schema([
    *(
        pa.field(name, pa.string(), nullable=False)
        for name in ("row_id", "diagnosis", "outcome", "mention")
    ),
    pa.field("notes", pa.int64(), nullable=False),
    *(pa.field(name, pa.string(), nullable=False) for name in RUN_DIGESTS),
])
VARIANT_ERRORS_SCHEMA: Final = pa.schema([
    *(
        pa.field(name, pa.string(), nullable=False)
        for name in ("row_id", "diagnosis", "variant", "outcome")
    ),
    pa.field("notes", pa.int64(), nullable=False),
    *(pa.field(name, pa.string(), nullable=False) for name in RUN_DIGESTS),
])
EXAMPLES_SCHEMA: Final = pa.schema([
    pa.field("row_id", pa.string(), nullable=False),
    pa.field("fold", pa.int64(), nullable=False),
    *(
        pa.field(name, pa.string(), nullable=False)
        for name in ("note_id", "diagnosis", "outcome", "mention")
    ),
    pa.field("mention_start", pa.int64(), nullable=True),
    pa.field("score", pa.float64(), nullable=False),
])


def _mention_status(status: AssertionStatus | None) -> str:
    return status if status is not None else "absent"


@dataclass(frozen=True)
class ParquetMentionCounts:
    """Zapisovač veřejných počtů podle zmínky."""

    path: Path

    def write(self, counts: Sequence[MentionCount]) -> None:
        """Zapíše počty včetně nul s otisky evaluace."""
        write_rows(
            self.path,
            (
                asdict(count) | {"mention": _mention_status(count.mention)}
                for count in counts
            ),
            MENTION_ERRORS_SCHEMA,
        )


@dataclass(frozen=True)
class ParquetVariantCounts:
    """Zapisovač veřejných počtů podle varianty."""

    path: Path

    def write(self, counts: Sequence[VariantCount]) -> None:
        """Zapíše počty včetně nul s otisky evaluace."""
        write_rows(self.path, map(asdict, counts), VARIANT_ERRORS_SCHEMA)


@dataclass(frozen=True)
class ParquetMisclassifications:
    """Zapisovač soukromých odkazů na chyby bez textů."""

    path: Path

    def write(self, errors: Sequence[Misclassification]) -> None:
        """Zapíše stavy a pozice nejsilnějších zmínek."""
        records = []
        for error in errors:
            record = asdict(error)
            record["mention"] = _mention_status(
                error.mention.status if error.mention else None
            )
            record["mention_start"] = error.mention.start if error.mention else None
            records.append(record)
        write_rows(self.path, records, EXAMPLES_SCHEMA)
