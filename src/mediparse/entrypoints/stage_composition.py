"""Sdílené skládání adaptérů nástrojů stupně."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from mediparse.application.ports.stage import StageServices
from mediparse.domain.environment import Environment
from mediparse.domain.inputs import InvalidInputError
from mediparse.infrastructure.hf_encoder import (
    ENCODER_PACKAGES,
    HfMeanEncoder,
    load_encoder,
)
from mediparse.infrastructure.note_embeddings import NoteEmbeddings
from mediparse.infrastructure.nvml_gpu import MonitoredHardware
from mediparse.infrastructure.optuna_search import OptunaStageSearch
from mediparse.infrastructure.package_versions import installed_versions
from mediparse.infrastructure.sklearn_split import StratifiedGroupFolds
from mediparse.infrastructure.sklearn_stage import SklearnStageScorer
from mediparse.infrastructure.torch_device import (
    NETWORK_PACKAGES,
    DevicePool,
    require_device,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path

    from mediparse.application.ports.experiment import (
        Clock,
        ModelCorpora,
        TextNormalizations,
    )
    from mediparse.application.ports.stage import StageOutputProgress, StageWorkspace
    from mediparse.domain.clinical_text import TextNormalization
    from mediparse.domain.environment import SourceRevision
    from mediparse.domain.representation import EncoderSpec
    from mediparse.domain.stage_tuning import StageTuningConfig


PACKAGES: Final = (
    "python",
    "numpy",
    "scipy",
    "scikit-learn",
    "lightgbm",
    "fasttext",
    "gensim",
    "joblib",
    "threadpoolctl",
    "optuna",
    "pyarrow",
    "pydantic",
)


def check_work_paths(*, scratch: Path, embeddings: Path, checkpoint: Path) -> None:
    """Ověří oddělení dočasných souborů od checkpointu.

    Raises:
        InvalidInputError: Scratch nebo cache leží uvnitř checkpointu.
    """
    # Pracovní adaptéry zakládají adresáře dřív než checkpoint zapíše svůj klíč.
    for path in (scratch, embeddings):
        if path.resolve().is_relative_to(checkpoint.resolve()):
            msg = "Scratch a cache embeddingů musí ležet mimo adresář checkpointu."
            raise InvalidInputError(msg)


def stage_packages(config: StageTuningConfig) -> dict[str, str]:
    """Ověří zařízení a zjistí verze knihoven stupně.

    Returns:
        Balíčky pro manifest a klíč checkpointu.
    """
    for spec in config.encoders:
        require_device(spec.device)
    if config.network is not None:
        require_device(config.network.device)
    versions = installed_versions(ENCODER_PACKAGES) if config.encoders else {}
    packages = installed_versions(PACKAGES) | versions
    if config.network is not None:
        packages |= installed_versions(NETWORK_PACKAGES)
    return packages


@dataclass(frozen=True, kw_only=True)
class StageProcess:
    """Provozní vstupy procesu nástrojů stupně."""

    environ: Mapping[str, str]
    revision: Callable[[], SourceRevision]
    clock: Clock
    encoders: Callable[[EncoderSpec], HfMeanEncoder] = load_encoder


@dataclass(frozen=True)
class StageEnvironmentFactory:
    """Ověření závislostí a revize zdrojového kódu."""

    revision: Callable[[], SourceRevision]

    def prepare(self, config: StageTuningConfig) -> Environment:
        """Ověří zařízení před načtením verze a revize.

        Returns:
            Prostředí běhu a checkpointu.
        """
        return Environment(packages=stage_packages(config), source=self.revision())


@dataclass(frozen=True, kw_only=True)
class SklearnStageWorkspace:
    """Pracovní adaptéry stupně s cache embeddingů a checkpointem."""

    embeddings: Path
    scratch: Path
    encoders: Callable[[EncoderSpec], HfMeanEncoder]
    jobs: int
    checkpoint_key: Callable[[str, Mapping[str, str]], str]
    checkpoint: Callable[[str], StageOutputProgress]

    def scorer(
        self,
        config: StageTuningConfig,
        environment: Environment,
        normalizations: Mapping[str, TextNormalization | None],
    ) -> SklearnStageScorer:
        """Složí scorer se společnou cache embeddingů.

        Returns:
            Adaptér pro kontrolu i ladění bodů stupně.
        """
        return SklearnStageScorer(
            config,
            normalizations,
            config.seed,
            self.scratch,
            NoteEmbeddings(
                self.embeddings,
                {name: environment.packages[name] for name in ENCODER_PACKAGES}
                if config.encoders
                else {},
                lambda spec: self.encoders(spec).embed,
            ),
            jobs=self.jobs,
            devices=DevicePool.of(config.encoders[0].device, config.concurrent_trials)
            if config.transformer is not None
            else None,
        )

    def progress(
        self, dataset_sha256: str, environment: Environment
    ) -> StageOutputProgress:
        """Složí checkpoint svázaný s korpusem a prostředím.

        Returns:
            Checkpoint pokusů a dokončených výstupů.
        """
        return self.checkpoint(
            self.checkpoint_key(dataset_sha256, environment.packages)
        )


def stage_services(
    process: StageProcess,
    *,
    corpora: ModelCorpora,
    normalizations: TextNormalizations,
    workspace: StageWorkspace,
) -> StageServices:
    """Doplní sdílené adaptéry obou nástrojů stupně.

    Returns:
        Služby vnějšího use casu.
    """
    return StageServices(
        corpora=corpora,
        normalizations=normalizations,
        environments=StageEnvironmentFactory(process.revision),
        hardware=MonitoredHardware(
            process.environ.get("CUDA_VISIBLE_DEVICES"),
            process.environ.get("CUDA_DEVICE_ORDER"),
        ),
        workspace=workspace,
        searches=OptunaStageSearch,
        partitioner=StratifiedGroupFolds(),
        clock=process.clock,
    )
