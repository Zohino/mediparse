"""Sdílené porty vstupů a provenance běhu."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mediparse.domain.digest import Loaded
    from mediparse.domain.environment import Environment
    from mediparse.domain.mimic_table import TableProvenance
    from mediparse.domain.synthetic_marker import SyntheticMarker


class LoadedInput[T](Protocol):
    """Vstupní hodnota s otiskem a jménem zdroje."""

    def read(self) -> Loaded[T]:
        """Načte hodnotu s provenancí."""


class Artifact(Protocol):
    """Pojmenovaný soubor vstupu nebo výstupu."""

    @property
    def source(self) -> str:
        """Vrátí jméno zdroje pro log."""

    def sha256(self) -> str:
        """Spočte otisk souboru."""


class SizedArtifact(Artifact, Protocol):
    """Artefakt s měřitelnou velikostí uložených souborů."""

    def size_bytes(self) -> int:
        """Vrátí součet velikostí souborů v bajtech."""


class EnvironmentPreparation[C](Protocol):
    """Příprava prostředí podle konfigurace výpočtu."""

    def prepare(self, config: C) -> Environment:
        """Ověří zařízení a zjistí balíčky i revizi zdrojů."""


class ManifestSink[M](Protocol):
    """Výstup záznamu běhu."""

    def write(self, manifest: M) -> None:
        """Zapíše záznam běhu."""


class EnvironmentSource(Protocol):
    """Prostředí výpočtu s pevnou sadou balíčků."""

    def capture(self) -> Environment:
        """Zjistí balíčky a revizi zdrojů."""


class TableSources(Protocol):
    """Provenance ověřených vstupních tabulek."""

    def read(self) -> Mapping[str, TableProvenance]:
        """Ověří a vrátí vazby vstupních tabulek."""


class SyntheticOrigin(Protocol):
    """Zdroj značky syntetického původu."""

    def read(self) -> SyntheticMarker | None:
        """Vrátí značku, nebo None pro neoznačené tabulky."""
