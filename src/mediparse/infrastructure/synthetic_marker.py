"""Značka adresáře s daty, která nepocházejí z MIMIC.

Potvrzuje syntetické tabulky i artefakty z nich odvozené; ``rows`` udává
počet syntetických zpráv zdroje.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from mediparse.domain.synthetic_marker import SyntheticMarker
from mediparse.infrastructure.input_file import parse_file
from mediparse.infrastructure.json_file import write_model

if TYPE_CHECKING:
    from pathlib import Path

MARKER_NAME: Final = "synthetic.json"


def write_marker(directory: Path, marker: SyntheticMarker) -> None:
    """Zapíše značku původu do adresáře syntetických dat."""
    write_model(directory / MARKER_NAME, marker)


def read_marker(directory: Path) -> SyntheticMarker | None:
    """Přečte značku adresáře.

    Returns:
        Značka, nebo ``None``, pokud soubor značky chybí.
    """
    path = directory / MARKER_NAME
    if not path.exists():
        return None
    return parse_file(path, SyntheticMarker.model_validate_json)


@dataclass(frozen=True)
class MarkerFile:
    """Značka syntetiky v adresáři tabulek."""

    directory: Path

    def read(self) -> SyntheticMarker | None:
        """Načte značku původu.

        Returns:
            Značka, nebo None, pokud chybí.
        """
        return read_marker(self.directory)
