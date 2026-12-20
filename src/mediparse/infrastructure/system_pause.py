"""Čekání podle hodin operačního systému."""

from dataclasses import dataclass
from time import sleep


@dataclass(frozen=True)
class SystemPause:
    """Pozastavení volajícího vlákna."""

    @staticmethod
    def sleep(seconds: float) -> None:
        """Počká zadaný počet sekund."""
        sleep(seconds)
