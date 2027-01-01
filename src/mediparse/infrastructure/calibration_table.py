"""Parquetový kontrakt veřejných metrik a pásem kalibrace."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Final

import pyarrow as pa

from mediparse.domain.validation_scoring import ValidationManifest
from mediparse.infrastructure.input_file import parse_file
from mediparse.infrastructure.metrics_table import RUN_DIGESTS
from mediparse.infrastructure.parquet_file import write_rows

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from mediparse.domain.calibration import CalibrationBinRecord, CalibrationRecord

_IDENTITY: Final = (
    pa.field("row_id", pa.string(), nullable=False),
    pa.field("diagnosis", pa.string(), nullable=False),
)
CALIBRATION_SCHEMA: Final = pa.schema([
    *_IDENTITY,
    *(
        pa.field(name, pa.float64(), nullable=False)
        for name in ("brier_mean", "brier_sd", "ece_mean", "ece_sd")
    ),
    *(pa.field(name, pa.string(), nullable=False) for name in RUN_DIGESTS),
])
CALIBRATION_BINS_SCHEMA: Final = pa.schema([
    *_IDENTITY,
    *(
        pa.field(name, pa.int64(), nullable=False)
        for name in ("bin", "notes", "positives")
    ),
    *(
        pa.field(name, pa.float64(), nullable=False)
        for name in ("mean_probability", "observed_share")
    ),
    *(pa.field(name, pa.string(), nullable=False) for name in RUN_DIGESTS),
])


@dataclass(frozen=True)
class ParquetCalibrationTable:
    """Zapisovač souhrnů Brier a ECE."""

    path: Path

    def write(self, records: Sequence[CalibrationRecord]) -> None:
        """Zapíše souhrny s pevným schématem."""
        write_rows(self.path, map(asdict, records), CALIBRATION_SCHEMA)


@dataclass(frozen=True)
class ParquetCalibrationBinTable:
    """Zapisovač sloučených pásem pravděpodobností."""

    path: Path

    def write(self, records: Sequence[CalibrationBinRecord]) -> None:
        """Zapíše pásma včetně podílů spočítaných v Pythonu."""
        write_rows(self.path, map(asdict, records), CALIBRATION_BINS_SCHEMA)


def load_validation_manifest(path: Path) -> ValidationManifest:
    """Načte a přísně ověří manifest validačních skóre.

    Returns:
        Manifest validačního skórování.
    """
    return parse_file(path, ValidationManifest.model_validate_json)
