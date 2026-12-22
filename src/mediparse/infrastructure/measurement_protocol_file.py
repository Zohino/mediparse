"""Načtení protokolu měření modelů."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mediparse.domain.measurement_protocol import MeasurementProtocol
from mediparse.infrastructure.input_file import parse_config_file

if TYPE_CHECKING:
    from pathlib import Path


def load_measurement_protocol(path: Path) -> MeasurementProtocol:
    """Přečte a přísně validuje protokol měření z JSON.

    Returns:
        Validovaný protokol měření.
    """
    return parse_config_file(path, MeasurementProtocol.model_validate_json)
