"""Opakovaná zátěž na pozadí se zastavením při opuštění okna."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from threading import Event, Thread
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable, Generator


@dataclass(frozen=True)
class ThreadLoad:
    """Běh kroku ve vlákně s přenosem výjimky do volajícího."""

    @staticmethod
    @contextmanager
    def running(step: Callable[[], None]) -> Generator[None]:
        """Opakuje krok a po uzavření kontextu počká na dokončení dávky.

        Yields:
            Okno souběžné zátěže.
        """
        stopped = Event()
        errors: list[BaseException] = []

        def work() -> None:
            try:
                while not stopped.is_set():
                    step()
            except BaseException as error:  # ruff: ignore[blind-except] — chyba se znovu vyhodí ve volajícím
                # Výjimka nesmí zaniknout ve vlákně a zanechat zdánlivě platné měření.
                errors.append(error)

        thread = Thread(target=work)
        thread.start()
        try:
            yield
        finally:
            stopped.set()
            thread.join()
        if errors:
            raise errors[0]
