"""Otisk souboru na disku, srovnatelný s výstupem ``sha256sum``."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mediparse.domain.digest import Loaded, listing_sha256
from mediparse.domain.inputs import InvalidInputError
from mediparse.infrastructure.input_file import input_errors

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
    with input_errors(path), path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def directory_sha256(path: Path) -> str:
    """Otiskne obsah adresáře výpisem relativních cest a SHA-256 souborů.

    Returns:
        SHA-256 seřazeného seznamu ve formátu sha256sum.

    Raises:
        InvalidInputError: Adresář chybí, je prázdný nebo jej nelze přečíst.
    """

    def raise_walk_error(error: OSError) -> None:
        raise error

    files = []
    with input_errors(path):
        for root, _, names in path.walk(on_error=raise_walk_error):
            for name in names:
                item = root / name
                files.append((item.relative_to(path).as_posix(), file_sha256(item)))
    if not files:
        msg = f"Adresář {path} chybí nebo je prázdný."
        raise InvalidInputError(msg)
    return listing_sha256(files)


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


@dataclass(frozen=True)
class DirectoryArtifact:
    """Adresář modelu s identitou všech souborů a jejich relativních cest."""

    path: Path

    @property
    def source(self) -> str:
        """Vrátí cestu adresáře.

        Returns:
            Textová cesta.
        """
        return str(self.path)

    def sha256(self) -> str:
        """Spočte otisk souborů adresáře.

        Returns:
            Hexadecimální SHA-256 výpisu.
        """
        return directory_sha256(self.path)
