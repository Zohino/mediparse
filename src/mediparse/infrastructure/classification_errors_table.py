"""Pevné kontrakty veřejných počtů a soukromých odkazů na chyby."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Final

import pyarrow as pa

from mediparse.infrastructure.parquet_file import write_rows

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from pathlib import Path

    from mediparse.domain.classification_errors import (
        MentionCount,
        Misclassification,
        VariantCount,
    )
    from mediparse.domain.run_table import VerifiedRow

_LINEAGE_FIELDS: Final = (
    "evaluation_manifest_sha256",
    "metrics_sha256",
    "dataset_sha256",
    "split_sha256",
)
MENTION_ERRORS_SCHEMA: Final = pa.schema([
    *(
        pa.field(name, pa.string(), nullable=False)
        for name in ("row_id", "diagnosis", "outcome", "mention")
    ),
    pa.field("notes", pa.int64(), nullable=False),
    *(pa.field(name, pa.string(), nullable=False) for name in _LINEAGE_FIELDS),
])
VARIANT_ERRORS_SCHEMA: Final = pa.schema([
    *(
        pa.field(name, pa.string(), nullable=False)
        for name in ("row_id", "diagnosis", "variant", "outcome")
    ),
    pa.field("notes", pa.int64(), nullable=False),
    *(pa.field(name, pa.string(), nullable=False) for name in _LINEAGE_FIELDS),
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


def _with_lineage(
    counts: Sequence[MentionCount] | Sequence[VariantCount], rows: Sequence[VerifiedRow]
) -> Iterator[dict[str, object]]:
    lineage = {
        row.manifest.value.row_id: dict(
            zip(
                _LINEAGE_FIELDS,
                (
                    row.manifest.sha256,
                    row.manifest.value.metrics_sha256,
                    row.manifest.value.dataset_sha256,
                    row.manifest.value.split_sha256,
                ),
                strict=True,
            )
        )
        for row in rows
    }
    for count in counts:
        record = asdict(count)
        if "mention" in record and record["mention"] is None:
            record["mention"] = "absent"
        yield record | lineage[count.row_id]


@dataclass(frozen=True)
class ParquetMentionCounts:
    """Zapisovač veřejných počtů podle zmínky."""

    path: Path

    def write(
        self, counts: Sequence[MentionCount], rows: Sequence[VerifiedRow]
    ) -> None:
        """Zapíše počty včetně nul s otisky evaluace."""
        write_rows(self.path, _with_lineage(counts, rows), MENTION_ERRORS_SCHEMA)


@dataclass(frozen=True)
class ParquetVariantCounts:
    """Zapisovač veřejných počtů podle varianty."""

    path: Path

    def write(
        self, counts: Sequence[VariantCount], rows: Sequence[VerifiedRow]
    ) -> None:
        """Zapíše počty včetně nul s otisky evaluace."""
        write_rows(self.path, _with_lineage(counts, rows), VARIANT_ERRORS_SCHEMA)


@dataclass(frozen=True)
class ParquetMisclassifications:
    """Zapisovač soukromých odkazů na chyby bez textů."""

    path: Path

    def write(self, errors: Sequence[Misclassification]) -> None:
        """Zapíše stavy a pozice nejsilnějších zmínek."""
        records = []
        for error in errors:
            record = asdict(error)
            record["mention"] = error.mention.status if error.mention else "absent"
            record["mention_start"] = error.mention.start if error.mention else None
            records.append(record)
        write_rows(self.path, records, EXAMPLES_SCHEMA)
