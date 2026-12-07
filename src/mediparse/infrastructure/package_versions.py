"""Verze nainstalovaných knihoven pro run manifest."""

from __future__ import annotations

import platform
from dataclasses import dataclass
from importlib.metadata import version
from typing import TYPE_CHECKING

from mediparse.domain.environment import Environment
from mediparse.domain.representation import ClassifierFamily, Word2VecRepresentation
from mediparse.infrastructure.hf_encoder import ENCODER_PACKAGES
from mediparse.infrastructure.torch_device import NETWORK_PACKAGES, require_device

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from mediparse.domain.environment import SourceRevision
    from mediparse.domain.stage_tuning import Branch, StageTuningConfig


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


def model_packages(
    config: StageTuningConfig, branch: Branch | None = None
) -> tuple[str, ...]:
    """Ověří zařízení a určí knihovny reprezentací a sítí bez balíčků ladění.

    Returns:
        Specifické balíčky modelu v pořadí bez opakování.
    """
    encoders = (
        config.encoders
        if branch is None
        else tuple(spec for spec in config.encoders if spec == branch.representation)
    )
    representations = (
        config.representations if branch is None else (branch.representation,)
    )
    network = (
        config.network
        if branch is None or branch.family.family is ClassifierFamily.MULTIRESCNN
        else None
    )
    devices = (
        tuple(spec.device for spec in encoders)
        + ((network.device,) if network is not None else ())
        if branch is None
        else config.branch_devices(branch)
    )
    for device in devices:
        require_device(device)
    packages = ENCODER_PACKAGES if encoders else ()
    if network is not None:
        packages += NETWORK_PACKAGES
    if network is not None or any(
        isinstance(rep, Word2VecRepresentation) for rep in representations
    ):
        packages += ("gensim",)
    return tuple(dict.fromkeys(packages))


@dataclass(frozen=True)
class InstalledModelEnvironment:
    """Knihovny a revize tréninku se zařízením pouze vybrané větve."""

    packages: tuple[str, ...]
    revision: Callable[[], SourceRevision]

    def capture(self, stage: StageTuningConfig, branch: Branch) -> Environment:
        """Ověří vybraný model a zachytí jeho skutečné knihovny.

        Returns:
            Prostředí bez závislostí nepoužitých větví stupně.
        """
        return InstalledEnvironment(
            tuple(dict.fromkeys((*self.packages, *model_packages(stage, branch)))),
            self.revision,
        ).capture()
