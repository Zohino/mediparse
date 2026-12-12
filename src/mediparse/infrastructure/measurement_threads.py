"""Dočasné nastavení vláken BLAS, OpenMP a načteného torch."""

from __future__ import annotations

import sys
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING

from threadpoolctl import threadpool_limits

if TYPE_CHECKING:
    from collections.abc import Generator


@dataclass(frozen=True)
class ProcessThreads:
    """Vlákna numerických knihoven procesu s obnovou původního nastavení."""

    @staticmethod
    @contextmanager
    def limit(threads: int) -> Generator[None]:
        """Omezí výpočetní knihovny po dobu měřené fáze.

        Yields:
            Okno s nastaveným počtem vláken.
        """
        # Torch načítají jen sítě; výchozí prostředí jej nemá a klasika jej nepotřebuje.
        torch = sys.modules.get("torch")
        previous = torch.get_num_threads() if torch is not None else None
        with threadpool_limits(limits=threads):
            try:
                if torch is not None:
                    torch.set_num_threads(threads)
                yield
            finally:
                if torch is not None:
                    torch.set_num_threads(previous)
