"""Sdílené porty korpusu: proudové čtení textů a zdroj kohorty."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping, Sequence
    from contextlib import AbstractContextManager

    from mediparse.domain.cohort import CohortCounts
    from mediparse.domain.diagnosis import Diagnosis
    from mediparse.domain.icd import RawCode
    from mediparse.domain.input_note import InputNote
    from mediparse.domain.language import Language
    from mediparse.domain.model_mentions import NoteMentions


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


class NoteStream(Protocol):
    """Proud zpráv kohorty s labely."""

    def stream(self) -> Iterator[InputNote]:
        """Čte zprávy v pořadí souboru."""


class NoteRows(NoteStream, Protocol):
    """Tabulka podporující levný počet a čtení úseku."""

    def count(self) -> int:
        """Vrátí počet zpráv tabulky."""

    def stream_rows(self, rows: range) -> Iterator[InputNote]:
        """Čte souvislý úsek zpráv v pořadí tabulky."""


class NoteSink(Protocol):
    """Proudový výstup zpráv s labely."""

    def write(self, notes: Iterable[InputNote]) -> None:
        """Zapíše zprávy z proudu."""


class Lemmatizer(Protocol):
    """Bezstavový převod jedné zprávy na lemmata."""

    def lemmatize(self, text: str) -> str:
        """Vrátí text zprávy s lemmaty místo povrchových tvarů."""


class NoteMentionsSink(Protocol):
    """Proudový zápis nálezů po zprávách."""

    def write(self, mentions: Iterable[NoteMentions]) -> None:
        """Zapíše i zprávy bez nálezu."""


class NoteMentionsSource(Protocol):
    """Proudové čtení nálezů v pořadí kohorty."""

    def read(self) -> Iterator[NoteMentions]:
        """Vrátí nálezy každé zprávy."""


class LemmatizerSource(Protocol):
    """Zdroj načítající model lemmatizátoru uvnitř měřeného okna."""

    def load(self) -> Lemmatizer:
        """Načte model lemmatizátoru."""


class Lemmatizers(Protocol):
    """Příprava knihovny a ověření modelu před měřením."""

    def prepare(self, language: Language) -> LemmatizerSource:
        """Připraví zdroj lemmatizátoru požadovaného jazyka."""
