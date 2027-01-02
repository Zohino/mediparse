"""Vstupní bod kroku Snakemake ``infer_model``: uložený model nad odloženými zprávami.

Cesty určuje pravidlo; skript workflow jen rozbalí objekt ``snakemake`` a zavolá
``main``. Čte kohortu a uložený model, proto běží tam, kde jsou data.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from random import Random
from typing import TYPE_CHECKING, Self

from mediparse.application.model_inference_run import ModelInferenceRun
from mediparse.entrypoints.cli import configure_logging, refusing_invalid_input
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.entrypoints.model_corpus import FileInputTables
from mediparse.infrastructure.branch_model_file import BranchModelDirectory
from mediparse.infrastructure.data_access_guard import check_inputs_access
from mediparse.infrastructure.file_digest import (
    DirectoryArtifact,
    FileArtifact,
    LoadedFile,
)
from mediparse.infrastructure.json_file import JsonModelFile
from mediparse.infrastructure.lemmatizers import (
    LEMMATIZER_PACKAGES,
    InstalledLemmatizers,
)
from mediparse.infrastructure.measurement_protocol_file import load_measurement_protocol
from mediparse.infrastructure.measurement_threads import ProcessThreads
from mediparse.infrastructure.nvml_gpu import MonitoredHardware
from mediparse.infrastructure.package_versions import TrainedModelEnvironment
from mediparse.infrastructure.perf_clock import PerfCounterClock
from mediparse.infrastructure.prediction_table import ParquetPredictionTable
from mediparse.infrastructure.run_manifest_file import load_run_manifest
from mediparse.infrastructure.source_revision import revision_source
from mediparse.infrastructure.torch_device import require_device
from mediparse.infrastructure.windows_energy import WindowsPackageEnergy

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from mediparse.application.ports.experiment import CpuPackageEnergy
    from mediparse.domain.environment import SourceRevision
    from mediparse.domain.representation import Device


@dataclass(frozen=True, kw_only=True)
class InferencePaths:
    """Vstupní a výstupní cesty inference modelu."""

    cohort: Path
    lemmas: Path
    training_manifest: Path
    protocol: Path
    manifest: Path
    lexicon: Path
    model: Path
    predictions: Path
    inference: Path
    costs: Path

    @classmethod
    def of(cls, inputs: Mapping[str, str], outputs: Mapping[str, str]) -> Self:
        """Složí cesty ze vstupů a výstupů pravidla.

        Returns:
            Úplné cesty inference podle pojmenovaných artefaktů.
        """
        return cls(
            **{
                name: Path(inputs[name])
                for name in (
                    "cohort",
                    "lemmas",
                    "training_manifest",
                    "protocol",
                    "lexicon",
                    "model",
                    "predictions",
                )
            },
            **{
                name: Path(outputs[name]) for name in ("manifest", "inference", "costs")
            },
        )


def main(*, paths: InferencePaths, threads: int, device: Device, log: Path) -> ExitCode:
    """Krok pravidla: diagnostika do souboru logu pravidla.

    Returns:
        Návratový kód kroku.
    """
    configure_logging(log)
    return run(
        environ=os.environ,
        paths=paths,
        threads=threads,
        device=device,
        revision=revision_source(os.environ, Path.cwd()),
        package_energy=WindowsPackageEnergy(),
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        cuda_device_order=os.environ.get("CUDA_DEVICE_ORDER"),
    )


# Revize i provozní vstupy se vkládají odděleně, aby run nezávisel na prostředí procesu.
@refusing_invalid_input
def run(  # ruff: ignore[too-many-arguments]
    *,
    environ: Mapping[str, str],
    paths: InferencePaths,
    threads: int,
    device: Device,
    revision: Callable[[], SourceRevision],
    package_energy: CpuPackageEnergy,
    cuda_visible_devices: str | None,
    cuda_device_order: str | None,
) -> ExitCode:
    """Složí inferenci z adaptérů, zapíše predikce, velikost, studený start a zahřáté náklady s HW.

    Returns:
        OK po zápisu predikcí, nákladů a manifestu; REFUSED pro neplatný vstup, nesoulad
        predikcí uloženého modelu s tréninkem, nezjistitelný HW, selhání měření GPU
        nebo čítače energie CPU a pro neoznačená data v prostředí, které nesmí číst MIMIC.
    """
    check_inputs_access(
        environ, (paths.cohort, paths.lemmas, paths.model, paths.predictions)
    )
    # Výchozí prostředí torch nemá a klasika na CPU ho nepotřebuje.
    if device == "cuda":
        require_device(device)
    ModelInferenceRun(
        training=LoadedFile(paths.training_manifest, load_run_manifest),
        protocol=LoadedFile(paths.protocol, load_measurement_protocol),
        manifest=JsonModelFile(paths.manifest),
        inference_file=FileArtifact(paths.inference),
        environment=TrainedModelEnvironment(revision, LEMMATIZER_PACKAGES),
        lemmatizers=InstalledLemmatizers(Path.cwd()),
        predictions_file=FileArtifact(paths.predictions),
        tables=FileInputTables(paths.cohort, paths.lemmas, paths.lexicon),
        predictions=ParquetPredictionTable(paths.predictions),
        model=BranchModelDirectory(paths.model, device=device),
        inference=ParquetPredictionTable(paths.inference),
        clock=PerfCounterClock(),
        package_energy=package_energy,
        threads=ProcessThreads(),
        thread_count=threads,
        device=device,
        random_source=Random,
        hardware=MonitoredHardware(cuda_visible_devices, cuda_device_order),
        model_file=DirectoryArtifact(paths.model),
        costs=JsonModelFile(paths.costs),
    ).run()
    return ExitCode.OK
