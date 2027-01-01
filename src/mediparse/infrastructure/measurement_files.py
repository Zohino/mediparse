"""Čtečky agregovaných měření a benchmarku kroku Snakemake."""

from __future__ import annotations

import csv
from io import StringIO
from typing import TYPE_CHECKING

from mediparse.domain.costs import InferenceCosts, TrainingCosts
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.measurement import StepBenchmark
from mediparse.domain.run_manifest import InferenceManifest
from mediparse.domain.validation_scoring import ValidationManifest
from mediparse.infrastructure.input_file import parse_file

if TYPE_CHECKING:
    from pathlib import Path


def load_training_costs(path: Path) -> TrainingCosts:
    """Načte měření GPU tréninku s přísným schématem.

    Returns:
        Validované náklady tréninku.
    """
    return parse_file(path, TrainingCosts.model_validate_json)


def load_inference_costs(path: Path) -> InferenceCosts:
    """Načte měření inference s přísným schématem.

    Returns:
        Validované náklady inference.
    """
    return parse_file(path, InferenceCosts.model_validate_json)


def load_inference_manifest(path: Path) -> InferenceManifest:
    """Načte původ inference s přísným schématem.

    Returns:
        Validovaný manifest inference.
    """
    return parse_file(path, InferenceManifest.model_validate_json)


def load_validation_manifest(path: Path) -> ValidationManifest:
    """Načte a přísně ověří manifest validačních skóre.

    Returns:
        Manifest validačního skórování.
    """
    return parse_file(path, ValidationManifest.model_validate_json)


def load_step_benchmark(path: Path) -> StepBenchmark:
    """Načte jediný řádek benchmarku a zachová NA jako nezměřeno.

    Returns:
        Čas a paměť celého kroku.

    Raises:
        InvalidInputError: Neplatný počet řádků, sloupec nebo číslo.
    """

    def parse(text: str) -> StepBenchmark:
        rows = list(csv.DictReader(StringIO(text), delimiter="\t"))
        if len(rows) != 1:
            msg = f"Benchmark {path} musí mít právě jeden datový řádek."
            raise InvalidInputError(msg)
        row = rows[0]
        try:
            seconds = float(row["s"])
            cpu_seconds = None if row["cpu_time"] == "NA" else float(row["cpu_time"])
            max_rss_mb = None if row["max_rss"] == "NA" else float(row["max_rss"])
        except (KeyError, TypeError, ValueError) as error:
            msg = f"Benchmark {path} nemá platné sloupce s, cpu_time a max_rss."
            raise InvalidInputError(msg) from error
        return StepBenchmark(
            seconds=seconds, cpu_seconds=cpu_seconds, max_rss_mb=max_rss_mb
        )

    return parse_file(path, parse)
