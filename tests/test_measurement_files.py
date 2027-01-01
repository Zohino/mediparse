"""Čtečky nákladů a benchmarků odmítají neplatné vstupy s cestou."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from mediparse.domain.costs import GpuMeasurement, TrainingCosts
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.measurement import StepBenchmark
from mediparse.domain.validation_scoring import ValidationManifest
from mediparse.infrastructure.measurement_files import (
    load_inference_costs,
    load_inference_manifest,
    load_step_benchmark,
    load_training_costs,
    load_validation_manifest,
)
from tests.manifest_support import inference_costs, inference_manifest

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


HEADER = (
    "s\th:m:s\tmax_rss\tmax_vms\tmax_uss\tmax_pss\tio_in\tio_out\tmean_load\tcpu_time\n"
)
ROW = "2413.04\t0:40:13\t33285.84\t37277.53\t32986.96\t33089.88\t0.00\t1915.30\t99.65\t2404.99\n"


def test_step_benchmark(tmp_path: Path) -> None:
    """Hodnoty Snakemake jsou sekundy, CPU-sekundy a MiB."""
    path = tmp_path / "benchmark.tsv"
    path.write_text(HEADER + ROW, encoding="utf-8")
    assert load_step_benchmark(path) == StepBenchmark(
        seconds=2413.04, cpu_seconds=2404.99, max_rss_mb=33285.84
    )
    path.write_text("s\tmax_rss\tcpu_time\n1\tNA\tNA\n", encoding="utf-8")
    assert load_step_benchmark(path) == StepBenchmark(
        seconds=1, cpu_seconds=None, max_rss_mb=None
    )


@pytest.mark.parametrize(
    "text",
    [
        HEADER,
        HEADER + ROW * 2,
        "max_rss\tcpu_time\n1\t2\n",
        "s\tmax_rss\tcpu_time\nx\t2\t3\n",
    ],
)
def test_invalid_benchmark(tmp_path: Path, text: str) -> None:
    """Více řádků, chybějící sloupec i nečíselný čas se odmítnou."""
    path = tmp_path / "invalid.tsv"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(InvalidInputError, match=str(path)):
        load_step_benchmark(path)


@pytest.mark.parametrize(
    ("load", "fields"),
    [
        (
            load_training_costs,
            load_validation_manifest,
            TrainingCosts(
                training_manifest_sha256="a" * 64,
                gpu=GpuMeasurement(seconds=0, devices=()),
            ).model_dump(mode="json"),
        ),
        (load_inference_costs, inference_costs((), ()).model_dump(mode="json")),
        (load_inference_manifest, inference_manifest().model_dump(mode="json")),
        (
            load_validation_manifest,
            ValidationManifest(
                training_manifest_sha256="a" * 64,
                model_files_sha256="b" * 64,
                dataset_sha256="c" * 64,
                split_sha256="d" * 64,
                lemmas_sha256=None,
                scores_sha256="e" * 64,
                validation_notes=4,
                environment=inference_manifest().environment,
            ).model_dump(mode="json"),
        ),
    ],
)
def test_measurement_loader_refuses_extra_field(
    tmp_path: Path, load: Callable, fields: dict
) -> None:
    """Cizí pole poruší schéma a hláška pojmenuje soubor."""
    path = tmp_path / "costs.json"
    path.write_text(json.dumps(fields | {"foreign": 1}), encoding="utf-8")
    with pytest.raises(InvalidInputError, match=str(path)):
        load(path)


def test_benchmark_preserves_validation_details(tmp_path: Path) -> None:
    """Chyba schématu zachová jméno pole i detail validace pydantic."""
    path = tmp_path / "negative.tsv"
    path.write_text("s\tmax_rss\tcpu_time\n-1\t2\t3\n", encoding="utf-8")
    with pytest.raises(
        InvalidInputError,
        match=rf"(?s){path} neodpovídá schématu:.*seconds.*greater_than_equal",
    ):
        load_step_benchmark(path)
