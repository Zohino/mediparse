"""Verze nainstalovaných knihoven pro run manifest."""

from __future__ import annotations

import platform
from dataclasses import dataclass
from importlib.metadata import version
from typing import TYPE_CHECKING

from mediparse.domain.environment import Environment
from mediparse.domain.representation import Word2VecRepresentation
from mediparse.infrastructure.hf_encoder import ENCODER_PACKAGES
from mediparse.infrastructure.torch_device import NETWORK_PACKAGES, require_device

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from mediparse.domain.environment import SourceRevision
    from mediparse.domain.stage_tuning import StageTuningConfig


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


def model_packages(config: StageTuningConfig) -> tuple[str, ...]:
    """Ověří zařízení a určí knihovny reprezentací a sítí bez balíčků ladění.

    Returns:
        Specifické balíčky modelu v pořadí bez opakování.
    """
    for spec in config.encoders:
        require_device(spec.device)
    packages = ENCODER_PACKAGES if config.encoders else ()
    if config.network is not None:
        require_device(config.network.device)
        packages += NETWORK_PACKAGES
    if config.network is not None or any(
        isinstance(rep, Word2VecRepresentation) for rep in config.representations
    ):
        packages += ("gensim",)
    return tuple(dict.fromkeys(packages))
