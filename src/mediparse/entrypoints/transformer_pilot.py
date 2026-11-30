"""Pilot transformeru mimo Snakemake.

Vstupy konfigurace jsou v config/, řádková data pod --data (resources/mimic),
agregáty pod --results (results).
Spuštění z kořene repa: pixi run --frozen -e gpu mediparse-transformer-pilot
Nad MIMIC spouští jen uživatel.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Self

from mediparse.application.transformer_pilot import TransformerPilot
from mediparse.domain.environment import Environment, SourceRevision
from mediparse.domain.run_manifest import TransformerPilotManifest
from mediparse.entrypoints.cli import (
    DataOption,
    ResultsOption,
    check_private_paths,
    command,
    configure_logging,
    invoke,
    refusing_invalid_input,
)
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.entrypoints.model_corpus import model_corpus
from mediparse.entrypoints.model_corpus_paths import ModelCorpusPaths
from mediparse.infrastructure.data_access_guard import check_inputs_access
from mediparse.infrastructure.file_digest import file_sha256
from mediparse.infrastructure.hf_encoder import ENCODER_PACKAGES
from mediparse.infrastructure.hf_pilot_trainer import HfPilotTrainer
from mediparse.infrastructure.json_file import write_model
from mediparse.infrastructure.machine_hardware import machine_hardware
from mediparse.infrastructure.nvml_gpu import gpu_monitor
from mediparse.infrastructure.package_versions import installed_versions
from mediparse.infrastructure.perf_clock import PerfCounterClock
from mediparse.infrastructure.repository_layout import DATA_ROOT, RESULTS_ROOT
from mediparse.infrastructure.sklearn_split import StratifiedGroupFolds
from mediparse.infrastructure.source_revision import revision_source
from mediparse.infrastructure.stage_config import load_pilot_config
from mediparse.infrastructure.torch_device import require_device
from mediparse.infrastructure.transformer_pilot_table import ParquetPilotSink

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from mediparse.application.ports.experiment import Clock, PilotTrainer
    from mediparse.domain.seed import Seed


@dataclass(frozen=True, kw_only=True)
class TransformerPilotPaths:
    """Konvenční vstupy korpusu a veřejné agregáty pilotu."""

    corpus: ModelCorpusPaths
    config: Path
    out: Path
    manifest: Path

    @classmethod
    def by_convention(cls, *, data: Path, results: Path) -> Self:
        """Odvodí cesty pilotu z kořenů dat a výsledků.

        Returns:
            Úplné cesty pilotu.

        Raises:
            InvalidInputError: Vstup korpusu leží pod veřejnými výsledky.
        """
        paths = cls(
            corpus=ModelCorpusPaths.by_convention(data=data),
            config=Path("config/transformer_pilot.json"),
            out=results / "pilot/transformer_pilot.parquet",
            manifest=results / "pilot/transformer_pilot_manifest.json",
        )
        check_private_paths(*paths.corpus.data, results=results)
        return paths


def main() -> ExitCode:
    """Spustí příkaz s konvenčními cestami.

    Returns:
        Návratový kód kroku.
    """
    configure_logging()
    return invoke(_command, description=__doc__)


@command
def _command(
    *, data: DataOption = DATA_ROOT, results: ResultsOption = RESULTS_ROOT
) -> ExitCode:
    """Sestaví cesty a předá běh kroku.

    Returns:
        Návratový kód kroku.
    """
    return run(
        environ=os.environ,
        paths=TransformerPilotPaths.by_convention(data=data, results=results),
        revision=revision_source(os.environ, Path.cwd()),
        clock=PerfCounterClock(),
    )


@refusing_invalid_input
def run(
    *,
    environ: Mapping[str, str],
    paths: TransformerPilotPaths,
    revision: Callable[[], SourceRevision],
    clock: Clock,
    trainer_factory: Callable[[Seed], PilotTrainer] = HfPilotTrainer,
) -> ExitCode:
    """Složí pilot po kontrole přístupu a dostupnosti encoderů.

    Returns:
        OK po zápisu agregátů a manifestu, jinak REFUSED.
    """
    check_inputs_access(environ, paths.corpus.data)
    config = load_pilot_config(paths.config)
    for variant in config.runs:
        require_device(variant.encoder.device)
    packages = installed_versions((
        "python",
        "numpy",
        "scikit-learn",
        "pyarrow",
        "pydantic",
        *ENCODER_PACKAGES,
    ))
    source = revision()
    corpus = model_corpus(
        paths.corpus, strip_diagnostic_sections=config.strip_diagnostic_sections
    )
    with gpu_monitor(
        environ.get("CUDA_VISIBLE_DEVICES"), environ.get("CUDA_DEVICE_ORDER")
    ) as monitor:
        hardware = machine_hardware(monitor.devices)
        report = TransformerPilot(
            table=corpus.table,
            split=corpus.split,
            partitioner=StratifiedGroupFolds(),
            trainer=trainer_factory(config.seed),
            sink=ParquetPilotSink(paths.out),
            clock=clock,
        ).run(config)
    write_model(
        paths.manifest,
        TransformerPilotManifest(
            encoders=tuple(variant.encoder for variant in config.runs),
            dataset_sha256=corpus.dataset_sha256,
            config_sha256=file_sha256(paths.config),
            split_seed=report.split_config.seed,
            split_folds=report.split_config.folds,
            split_sha256=report.split_sha256,
            seed=config.seed,
            seconds=report.seconds,
            sample_notes=report.sample_notes,
            sample_patients=report.sample_patients,
            development_notes=report.development_notes,
            development_patients=report.development_patients,
            results_sha256=file_sha256(paths.out),
            diagnostic_strip=corpus.strip,
            environment=Environment(packages=packages, source=source),
            hardware=hardware,
        ),
    )
    return ExitCode.OK
