"""Sdílené porty korpusu: proudové čtení textů a zdroj kohorty."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence
    from contextlib import AbstractContextManager

    from mediparse.domain.cohort import CohortCounts, RawCode
    from mediparse.domain.diagnosis import Diagnosis


class NoteTexts(Protocol):
    """Zdroj textů celé tabulky v pořadí souboru."""

    def batches(self) -> Iterable[Sequence[tuple[str, str]]]:
        """Vrátí dávky dvojic identifikátor a text."""
        ...


class SelectedCohort(Protocol):
    """Vybraná kohorta: agregáty k posouzení a zápis přesně těch zpráv, které počítají."""

    @property
    def counts(self) -> CohortCounts:
        """Trychtýř a počty pozitivních zpráv vybrané kohorty."""

    def write(self) -> None:
        """Zapíše vybranou kohortu."""


class CohortSource(Protocol):
    """Tabulky, z nichž kohorta vzniká, a místo, kam se zapisuje."""

    def codes(self) -> Iterable[RawCode]:
        """Odlišné dvojice verze a kódu z tabulky diagnóz."""

    def select(
        self, labels: Mapping[RawCode, Diagnosis]
    ) -> AbstractContextManager[SelectedCohort]:
        """Vybere zprávy kohorty a označí je; výběr žije do opuštění kontextu."""
