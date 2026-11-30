"""Otisk souboru na disku, srovnatelný s výstupem ``sha256sum``."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mediparse.domain.digest import Loaded
from mediparse.domain.inputs import InvalidInputError

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


def file_sha256(path: Path) -> str:
    """SHA-256 souboru čteného proudově, bez načtení celého souboru do paměti.

    Returns:
        Hexadecimální otisk.

    Raises:
        InvalidInputError: Soubor neexistuje nebo ho nelze přečíst.
    """
    try:
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    except FileNotFoundError as error:
        msg = f"Soubor {path} neexistuje."
        raise InvalidInputError(msg) from error
    except OSError as error:
        msg = f"Soubor {path} nelze přečíst."
        raise InvalidInputError(msg) from error


@dataclass(frozen=True)
class LoadedFile[T]:
    """Hodnota načtená ze souboru s jeho provenancí."""

    path: Path
    load: Callable[[Path], T]

    def read(self) -> Loaded[T]:
        """Načte hodnotu před výpočtem otisku.

        Returns:
            Hodnota, SHA-256 a cesta vstupního souboru.
        """
        return Loaded(self.load(self.path), file_sha256(self.path), str(self.path))


@dataclass(frozen=True)
class FileArtifact:
    """Soubor s názvem pro log a otiskem aktuálních bajtů."""

    path: Path

    @property
    def source(self) -> str:
        """Vrátí cestu souboru.

        Returns:
            Textová cesta.
        """
        return str(self.path)

    def sha256(self) -> str:
        """Spočte otisk souboru.

        Returns:
            Hexadecimální SHA-256.
        """
        return file_sha256(self.path)
