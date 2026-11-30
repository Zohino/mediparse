"""Verze nainstalovaných knihoven pro run manifest."""

from __future__ import annotations

import platform
from dataclasses import dataclass
from importlib.metadata import version
from typing import TYPE_CHECKING

from mediparse.domain.environment import Environment

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from mediparse.domain.environment import SourceRevision


def installed_versions(names: Iterable[str]) -> dict[str, str]:
    """Zjistí verze pojmenovaných balíčků; ``python`` je verze interpretu.

    Neznámý balíček je chyba programu a projde výjimkou ``PackageNotFoundError``.

    Returns:
        Název balíčku a jeho verze ve vstupním pořadí.
    """
    return {
        name: platform.python_version() if name == "python" else version(name)
        for name in names
    }


@dataclass(frozen=True)
class InstalledEnvironment:
    """Prostředí nainstalovaných balíčků a zdrojové revize."""

    packages: tuple[str, ...]
    revision: Callable[[], SourceRevision]

    def capture(self) -> Environment:
        """Zjistí verze balíčků a revizi.

        Returns:
            Prostředí běhu.
        """
        return Environment(
            packages=installed_versions(self.packages), source=self.revision()
        )
