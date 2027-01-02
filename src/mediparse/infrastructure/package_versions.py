"""Verze nainstalovaných knihoven pro run manifest."""

from __future__ import annotations

import platform
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING

from mediparse.domain.environment import Environment
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.representation import Word2VecRepresentation
from mediparse.infrastructure.hf_encoder import ENCODER_PACKAGES
from mediparse.infrastructure.torch_device import NETWORK_PACKAGES, require_device

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from mediparse.domain.environment import SourceRevision
    from mediparse.domain.run_manifest import RunManifest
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
    encoders = config.encoders if branch is None else config.branch_encoders(branch)
    representations = (
        config.representations if branch is None else (branch.representation,)
    )
    network = config.network if branch is None else config.branch_network(branch)
    for spec in encoders:
        require_device(spec.device)
    packages = ENCODER_PACKAGES if encoders else ()
    if network is not None:
        require_device(network.device)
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


@dataclass(frozen=True)
class TrainedModelEnvironment:
    """Knihovny tréninku a případné živé lemmatizace při měření."""

    revision: Callable[[], SourceRevision]
    lemmatizer_packages: tuple[str, ...] = ()

    def prepare(self, config: RunManifest) -> Environment:
        """Zachytí aktuální knihovny modelu a revizi před jeho načtením.

        Returns:
            Prostředí inference.

        Raises:
            InvalidInputError: Některá knihovna modelu nebo lemmatizace není instalovaná.
        """
        packages = tuple(config.environment.packages)
        if config.input.lemmatized:
            packages += self.lemmatizer_packages
        try:
            return InstalledEnvironment(packages, self.revision).capture()
        except PackageNotFoundError as error:
            msg = f"Chybí balíček prostředí modelu: {error.name}."
            raise InvalidInputError(msg) from error
