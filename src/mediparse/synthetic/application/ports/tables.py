"""Porty čtení a zápisu syntetických tabulek a jejich značky."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from mediparse.domain.synthetic_marker import SyntheticMarker


class SyntheticTableSink(Protocol):
    """Cíl tabulek a značky syntetického původu."""

    @property
    def target(self) -> str:
        """Vrátí místo zápisu pro log."""

    def write(
        self, table: str, columns: Sequence[str], rows: Sequence[Mapping[str, str]]
    ) -> None:
        """Zapíše tabulku se sloupci v zadaném pořadí."""

    def mark(self, marker: SyntheticMarker) -> None:
        """Označí dokončený zápis syntetických tabulek."""


class SyntheticTableSource(Protocol):
    """Zdroj tabulek s ověřeným syntetickým původem."""

    def read(self, table: str, columns: Sequence[str]) -> list[dict[str, str]]:
        """Přečte tabulku se sloupci v zadaném pořadí.

        Returns:
            Řádky řetězcové tabulky.

        Raises:
            InvalidInputError: Adresář nemá značku syntetiky, tabulka chybí
                nebo má jiné schéma.
        """
