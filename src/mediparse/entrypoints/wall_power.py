"""Kontrola odhadu energie wattmetrem mimo Snakemake.

Spuštění: pixi run --frozen -e gpu mediparse-wall-power en-classical --device cpu
Nad MIMIC spouští jen uživatel. Baterie má být na limitu nabíjení,
jas displeje stálý a ostatní programy zavřené.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from random import Random
from typing import TYPE_CHECKING, Annotated, Self

import typer

from mediparse.application.wall_power import WallPowerRun
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.representation import Device
from mediparse.domain.run_manifest import ensure_lineage
from mediparse.domain.wall_power import POWER_PLAN, PowerPlan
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
from mediparse.entrypoints.model_corpus import FileInputTables
from mediparse.entrypoints.model_corpus_paths import ModelCorpusPaths
from mediparse.entrypoints.stage_paths import experiment_row_paths
from mediparse.entrypoints.workflow_code import row_device
from mediparse.infrastructure.branch_model_file import BranchModelDirectory
from mediparse.infrastructure.console_power_meter import ConsolePowerMeter
from mediparse.infrastructure.cost_model_file import load_cost_model
from mediparse.infrastructure.data_access_guard import check_inputs_access
from mediparse.infrastructure.file_digest import (
    DirectoryArtifact,
    FileArtifact,
    LoadedFile,
)
from mediparse.infrastructure.json_file import JsonModelFile
from mediparse.infrastructure.measurement_files import load_inference_manifest
from mediparse.infrastructure.measurement_protocol_file import load_measurement_protocol
from mediparse.infrastructure.measurement_threads import ProcessThreads
from mediparse.infrastructure.nvml_gpu import MonitoredHardware
from mediparse.infrastructure.package_versions import TrainedModelEnvironment
from mediparse.infrastructure.perf_clock import PerfCounterClock, ProcessTimeClock
from mediparse.infrastructure.prediction_table import ParquetPredictionTable
from mediparse.infrastructure.repository_layout import DATA_ROOT, RESULTS_ROOT
from mediparse.infrastructure.run_manifest_file import load_run_manifest
from mediparse.infrastructure.source_revision import revision_source
from mediparse.infrastructure.system_pause import SystemPause
from mediparse.infrastructure.thread_load import ThreadLoad
from mediparse.infrastructure.torch_device import require_device

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from mediparse.application.wall_power import Pause, PowerMeter
    from mediparse.domain.environment import SourceRevision


@dataclass(frozen=True, kw_only=True)
class WallPowerPaths:
    """Soukromé vstupy modelu a veřejný záznam kontroly wattmetrem."""

    cohort: Path
    lemmas: Path
    lexicon: Path
    model: Path
    predictions: Path
    training_manifest: Path
    inference_manifest: Path
    protocol: Path
    cost_model: Path
    out: Path

    @classmethod
    def by_convention(
        cls, *, row: str, fold: int, device: Device, data: Path, results: Path
    ) -> Self:
        """Odvodí vstupy foldu a cestu veřejného srovnání.

        Returns:
            Cesty jednoho modelu a jeho měření.
        """
        corpus = ModelCorpusPaths.by_convention(data=data)
        experiment = experiment_row_paths(results / "experiment", row, fold)
        paths = cls(
            cohort=corpus.cohort,
            lemmas=corpus.lemmas,
            lexicon=corpus.lexicon,
            model=data / f"model-{row}-fold-{fold}",
            predictions=data / f"predictions-{row}-fold-{fold}.parquet",
            training_manifest=experiment["training_manifest"],
            inference_manifest=experiment["inference_manifest"],
            protocol=Path("config/measurement_protocol.json"),
            cost_model=Path("config/cost_model.json"),
            out=results / f"wall_power/{row}-fold-{fold}-{device}.json",
        )
        check_private_paths(
            paths.cohort, paths.lemmas, paths.model, paths.predictions, results=results
        )
        return paths


def main() -> ExitCode:
    """Spustí příkaz kontroly wattmetrem.

    Returns:
        Návratový kód příkazu.
    """
    configure_logging()
    return invoke(_command, description=__doc__)


@command
def _command(
    row: Annotated[str, typer.Argument(metavar="ROW")],
    *,
    device: Annotated[Device, typer.Option(help="Zařízení měřeného modelu.")],
    fold: Annotated[int, typer.Option(min=0)] = 0,
    data: DataOption = DATA_ROOT,
    results: ResultsOption = RESULTS_ROOT,
) -> ExitCode:
    """Sestaví konvenční cesty a skutečné adaptéry měření.

    Returns:
        Návratový kód měření.
    """
    return run(
        environ=os.environ,
        paths=WallPowerPaths.by_convention(
            row=row, fold=fold, device=device, data=data, results=results
        ),
        device=device,
        row=row,
        fold=fold,
        threads=os.process_cpu_count() or 1,
        revision=revision_source(os.environ, Path.cwd()),
        meter=ConsolePowerMeter(),
        pause=SystemPause(),
    )


@refusing_invalid_input
def run(  # ruff: ignore[too-many-arguments]
    *,
    environ: Mapping[str, str],
    paths: WallPowerPaths,
    device: Device,
    row: str,
    fold: int,
    threads: int,
    revision: Callable[[], SourceRevision],
    meter: PowerMeter,
    pause: Pause,
    plan: PowerPlan = POWER_PLAN,
) -> ExitCode:
    """Složí měření po kontrole datového přístupu a identity foldu.

    Returns:
        OK po zápisu srovnání, REFUSED pro neplatné vstupy nebo měření.

    Raises:
        InvalidInputError: Vítěz na GPU neběží; dekorátor chybu převádí na REFUSED.
    """
    check_inputs_access(
        environ, (paths.cohort, paths.lemmas, paths.model, paths.predictions)
    )
    if device == "cuda":
        require_device(device)
    training = LoadedFile(paths.training_manifest, load_run_manifest)
    manifest = training.read().value
    ensure_lineage(
        manifest,
        {"row_id": row, "fold": fold, "lemmas_sha256": None},
        subject="Manifest tréninku neodpovídá zvolenému foldu",
    )
    if (
        device == "cuda"
        and row_device("config/matrix.json", row, "config/training.json") != "cuda"
    ):
        msg = f"Vítěz řádku {row} neběží na GPU."
        raise InvalidInputError(msg)
    WallPowerRun(
        training=training,
        inference=LoadedFile(paths.inference_manifest, load_inference_manifest),
        protocol=LoadedFile(paths.protocol, load_measurement_protocol),
        cost_model=LoadedFile(paths.cost_model, load_cost_model),
        predictions_file=FileArtifact(paths.predictions),
        predictions=ParquetPredictionTable(paths.predictions),
        tables=FileInputTables(paths.cohort, paths.lemmas, paths.lexicon),
        model=BranchModelDirectory(paths.model, device=device),
        model_file=DirectoryArtifact(paths.model),
        environment=TrainedModelEnvironment(revision),
        hardware=MonitoredHardware(
            environ.get("CUDA_VISIBLE_DEVICES"), environ.get("CUDA_DEVICE_ORDER")
        ),
        clock=PerfCounterClock(),
        cpu_clock=ProcessTimeClock(),
        threads=ProcessThreads(),
        thread_count=threads,
        random_source=Random,
        meter=meter,
        pause=pause,
        load=ThreadLoad(),
        plan=plan,
        device=device,
        output=JsonModelFile(paths.out),
    ).run()
    return ExitCode.OK
