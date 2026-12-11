"""Vstupní bod kroku Snakemake ``infer_model``: uložený model nad odloženými zprávami.

Cesty určuje pravidlo; skript workflow jen rozbalí objekt ``snakemake`` a zavolá
``main``. Čte kohortu a uložený model, proto běží tam, kde jsou data.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from random import Random
from typing import TYPE_CHECKING, Final

from mediparse.application.model_inference_run import ModelInferenceRun
from mediparse.domain.costs import LatencyPlan
from mediparse.entrypoints.cli import configure_logging, refusing_invalid_input
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.entrypoints.model_corpus import FileInputTables
from mediparse.infrastructure.branch_model_file import BranchModelDirectory
from mediparse.infrastructure.data_access_guard import check_inputs_access
from mediparse.infrastructure.file_digest import FileArtifact, LoadedFile
from mediparse.infrastructure.json_file import JsonModelFile
from mediparse.infrastructure.measurement_threads import ProcessThreads
from mediparse.infrastructure.nvml_gpu import MonitoredHardware
from mediparse.infrastructure.perf_clock import PerfCounterClock, ProcessTimeClock
from mediparse.infrastructure.prediction_table import ParquetPredictionTable
from mediparse.infrastructure.run_manifest_file import load_run_manifest

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

LATENCY_PLAN: Final = LatencyPlan(warmup=10, samples=100, seed=0)


@dataclass(frozen=True, kw_only=True)
class InferencePaths:
    """Vstupní a výstupní cesty inference modelu."""

    cohort: Path
    lemmas: Path
    manifest: Path
    lexicon: Path
    model: Path
    predictions: Path
    inference: Path
    costs: Path


def main(*, paths: InferencePaths, threads: int, log: Path) -> ExitCode:
    """Krok pravidla: diagnostika do souboru logu pravidla.

    Returns:
        Návratový kód kroku.
    """
    configure_logging(log)
    return run(
        environ=os.environ,
        paths=paths,
        threads=threads,
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        cuda_device_order=os.environ.get("CUDA_DEVICE_ORDER"),
    )


@refusing_invalid_input
def run(
    *,
    environ: Mapping[str, str],
    paths: InferencePaths,
    threads: int,
    cuda_visible_devices: str | None,
    cuda_device_order: str | None,
) -> ExitCode:
    """Složí inferenci z adaptérů, zapíše predikce a agregované náklady s HW stroje.

    Returns:
        OK po zápisu predikcí a nákladů; REFUSED pro neplatný vstup, nesoulad
        predikcí uloženého modelu s tréninkem, nezjistitelný HW, selhání měření GPU
        a pro neoznačená data v prostředí, které nesmí číst MIMIC.
    """
    check_inputs_access(
        environ, (paths.cohort, paths.lemmas, paths.model, paths.predictions)
    )
    ModelInferenceRun(
        manifest=LoadedFile(paths.manifest, load_run_manifest),
        predictions_file=FileArtifact(paths.predictions),
        tables=FileInputTables(paths.cohort, paths.lemmas, paths.lexicon),
        predictions=ParquetPredictionTable(paths.predictions),
        model=BranchModelDirectory(paths.model),
        inference=ParquetPredictionTable(paths.inference),
        clock=PerfCounterClock(),
        cpu_clock=ProcessTimeClock(),
        threads=ProcessThreads(),
        thread_count=threads,
        random_source=Random,
        plan=LATENCY_PLAN,
        hardware=MonitoredHardware(cuda_visible_devices, cuda_device_order),
        model_file=FileArtifact(paths.model),
        costs=JsonModelFile(paths.costs),
    ).run()
    return ExitCode.OK
