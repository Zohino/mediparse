"""Souborové adaptéry syntetických tabulek a značek."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

from mediparse.domain.inputs import InvalidInputError
from mediparse.infrastructure.file_digest import file_sha256
from mediparse.infrastructure.parquet_file import read_string_table, write_string_table
from mediparse.infrastructure.synthetic_marker import read_marker, write_marker
from mediparse.infrastructure.table_provenance import write_table_provenance

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from mediparse.domain.synthetic_marker import SyntheticMarker


SYNTHETIC_MIMIC_TABLES: Final = Path("build/smoketest/parquet")


@dataclass(frozen=True)
class TableDirectory:
    """Tabulky parquet a značka v jednom adresáři."""

    directory: Path

    @property
    def target(self) -> str:
        """Vrátí adresář zápisu pro log."""
        return str(self.directory)

    def read(self, table: str, columns: Sequence[str]) -> list[dict[str, str]]:
        """Přečte řetězcovou tabulku z označeného adresáře.

        Returns:
            Řádky v pořadí souboru.

        Raises:
            InvalidInputError: Chybí značka syntetiky či tabulka nebo nesedí schéma.
        """
        if read_marker(self.directory) is None:
            msg = f"Adresář {self.directory} nemá značku syntetiky synthetic.json."
            raise InvalidInputError(msg)
        return read_string_table(self.directory / f"{table}.parquet", columns)

    def write(
        self, table: str, columns: Sequence[str], rows: Sequence[Mapping[str, str]]
    ) -> None:
        """Zapíše tabulku do adresáře."""
        write_string_table(self.directory / f"{table}.parquet", columns, rows)

    def mark(self, marker: SyntheticMarker) -> None:
        """Označí adresář tabulek jako syntetický."""
        write_marker(self.directory, marker)


@dataclass(frozen=True)
class SyntheticMimicTables:
    """Tabulky smoketestu s provenancí a značkami tabulek i artefaktů.

    Zapisuje jen tabulky z files; jiné jméno vyvolá KeyError jako porušení
    invariantu exportu syntetického MIMIC.
    """

    directory: Path
    files: Mapping[str, Path]
    artifacts: Path

    @property
    def target(self) -> str:
        """Vrátí adresář tabulek pro log."""
        return str(self.directory)

    def write(
        self, table: str, columns: Sequence[str], rows: Sequence[Mapping[str, str]]
    ) -> None:
        """Zapíše tabulku a její provenanci."""
        path = self.files[table]
        write_string_table(path, columns, rows)
        # Syntetika nemá CSV; .invalid odliší její původ od skutečných tabulek MIMIC.
        write_table_provenance(
            path,
            source=f"https://mediparse.invalid/synthetic/{table}",
            source_sha256=file_sha256(path),
        )

    def mark(self, marker: SyntheticMarker) -> None:
        """Označí adresář tabulek i odvozených artefaktů."""
        write_marker(self.directory, marker)
        write_marker(self.artifacts, marker)
