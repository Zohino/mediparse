"""Společné řízení platnosti a publikace cache měření."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from contextlib import AbstractContextManager

logger = logging.getLogger(__name__)


class MeasurementCache[S](Protocol):
    """Klíč, platnost a transakční výstup měření."""

    @property
    def source(self) -> str:
        """Vrátí cestu cache pro log."""

    def key(self) -> str:
        """Spočte aktuální klíč vstupů."""

    def is_current(self, key: str) -> bool:
        """Ověří platnost cache pro klíč."""

    def pending(self, key: str) -> AbstractContextManager[S]:
        """Otevře výstup publikovaný jen při úspěchu."""


class Measurement[S](Protocol):
    """Měření zapisující do poskytnutého výstupu."""

    def measure(self, sink: S) -> int:
        """Zapíše měření a vrátí počet zpráv."""


@dataclass(frozen=True)
class CachedMeasurement[S]:
    """Spočítá měření pouze při neplatné cache."""

    cache: MeasurementCache[S]
    measurement: Measurement[S]

    def run(self) -> bool:
        """Ověří cache a případně publikuje nové měření.

        Returns:
            Zda měření proběhlo.
        """
        key = self.cache.key()
        if self.cache.is_current(key):
            logger.info("Cache %s platí.", self.cache.source)
            return False
        with self.cache.pending(key) as sink:
            total = self.measurement.measure(sink)
        logger.info("Měření zapsáno do %s: %d zpráv.", self.cache.source, total)
        return True
