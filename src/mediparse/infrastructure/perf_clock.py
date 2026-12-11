"""Monotonní hodiny s nejvyšším dostupným rozlišením pro krátké intervaly."""

from dataclasses import dataclass
from time import perf_counter, process_time


@dataclass(frozen=True)
class PerfCounterClock:
    """Adaptér hodin nad čítačem výkonu systému."""

    @staticmethod
    def now() -> float:
        """Přečte monotonní čas v sekundách.

        Returns:
            Stav čítače, jehož rozdíl mezi voláními je uplynulý čas.
        """
        return perf_counter()


@dataclass(frozen=True)
class ProcessTimeClock:
    """CPU čas procesu přes všechna vlákna, uživatelský i systémový."""

    @staticmethod
    def now() -> float:
        """Přečte spotřebované CPU-sekundy procesu.

        Returns:
            CPU čas od začátku procesu.
        """
        return process_time()
