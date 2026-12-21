"""Percentily nákladů podle ručního výpočtu nejbližšího pořadí."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from mediparse.domain.costs import (
    BatchThroughput,
    GpuMeasurement,
    InferenceCosts,
    LatencyPlan,
    TrainingCosts,
    latency,
    nearest_rank,
)
from mediparse.domain.environment import GpuDevice
from tests.manifest_support import gpu_usage, inference_costs

if TYPE_CHECKING:
    from collections.abc import Sequence


def test_latency_plan_requires_at_least_one_sample() -> None:
    """Plán bez měřených vzorků nemá definovanou latenci."""
    with pytest.raises(ValidationError, match="samples"):
        LatencyPlan(warmup=0, samples=0, seed=0)


def test_nearest_rank_of_three_unsorted_values() -> None:
    """ceil(1,5) = 2: medián je druhá nejmenší skutečně naměřená hodnota."""
    assert nearest_rank([0.3, 0.1, 0.2], 50) == pytest.approx(0.2)


@pytest.mark.parametrize(
    ("values", "percent", "expected"),
    [(range(1, 101), 7, 7), ([0.1, 0.2], 0.5, 0.1)],
)
def test_nearest_rank_keeps_exact_and_fractional_ranks(
    values: Sequence[float], percent: float, expected: float
) -> None:
    """Sedm procent ze sta má pořadí 7, půl procenta ze dvou má pořadí 1."""
    assert nearest_rank(values, percent) == expected


@pytest.mark.parametrize(
    ("durations", "p50", "p95"),
    [
        ([1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1], 0.5, 1.0),
        (list(range(1, 21)), 10, 19),
        ([0.7], 0.7, 0.7),
    ],
)
def test_latency_uses_nearest_rank(
    durations: list[float], p50: float, p95: float
) -> None:
    """Ruční pořadí jsou 5 a 10 z deseti, 10 a 19 z dvaceti, 1 z jedné."""
    result = latency(durations)

    assert result.samples == len(durations)
    assert result.p50_seconds == p50
    assert result.p95_seconds == p95


@pytest.mark.parametrize(("values", "percent"), [([], 50), ([0.1], 0), ([0.1], 101)])
def test_undefined_percentile_is_rejected(values: list[float], percent: float) -> None:
    """Prázdný soubor a percentil mimo (0, 100] nemají definované pořadí."""
    with pytest.raises(ValueError, match=r"neprázdný vstup.*percent"):
        nearest_rank(values, percent)


@given(st.lists(st.floats(min_value=0, max_value=1e6), min_size=1, max_size=100))
def test_latency_percentiles_are_ordered_observed_values(
    durations: list[float],
) -> None:
    """Percentil neinterpoluje a vyšší percentil nemůže být menší."""
    result = latency(durations)

    assert result.p50_seconds in durations
    assert result.p95_seconds in durations
    assert result.p50_seconds <= result.p95_seconds


@given(st.lists(st.floats(min_value=0, max_value=1e6), min_size=1, max_size=100))
def test_full_percentile_is_maximum(values: list[float]) -> None:
    """Stý percentil má pořadí n a je největší hodnotou neprázdného vstupu."""
    assert nearest_rank(values, 100) == max(values)


def test_gpu_peak_cannot_be_below_start() -> None:
    """Špička nemůže být nižší než první měřená paměť."""
    with pytest.raises(ValidationError, match="špičk"):
        gpu_usage(peak=99)


def test_unsupported_energy_is_accepted() -> None:
    """Nepodporovaný čítač nebrání měření paměti."""
    assert gpu_usage(energy=None).energy_joules is None


def test_negative_energy_is_rejected() -> None:
    """Obrácené odečtení čítačů není platná energie."""
    with pytest.raises(ValidationError, match="energy_joules"):
        gpu_usage(energy=-3.5)


def test_empty_gpu_measurement_is_accepted() -> None:
    """Stroj bez GPU nese prázdný hardware i měření."""
    assert inference_costs((), ()).gpu.devices == ()


@pytest.mark.parametrize("indices", [(), (0,), (1, 0)])
def test_inference_requires_exact_hardware_gpu_order(indices: tuple[int, ...]) -> None:
    """Chybějící zařízení i záměnu pořadí odmítne provenance nákladů."""
    first = gpu_usage()
    second = first.model_copy(
        update={"device": GpuDevice(name="Other GPU", memory_total_bytes=2000)}
    )
    usages = (first, second)
    with pytest.raises(ValidationError, match="zařízení"):
        inference_costs(
            tuple(usage.device for usage in usages), tuple(usages[i] for i in indices)
        )


def test_training_costs_roundtrip() -> None:
    """Náklady tréninku jsou samostatně čitelným měřením GPU."""
    costs = TrainingCosts(
        training_manifest_sha256="a" * 64,
        gpu=GpuMeasurement(seconds=1.0, devices=(gpu_usage(),)),
    )
    assert TrainingCosts.model_validate_json(costs.model_dump_json()) == costs


def test_negative_gpu_window_is_rejected() -> None:
    """Záporná délka okna nemůže vyjadřovat spotřebovaný čas GPU."""
    with pytest.raises(ValidationError, match="seconds"):
        GpuMeasurement(seconds=-1.0, devices=())


def test_latency_plan_requires_seed() -> None:
    """Bez seedu nelze reprodukovat výběr zpráv latence."""
    with pytest.raises(ValidationError, match="seed"):
        LatencyPlan.model_validate({"warmup": 0, "samples": 1})


def test_negative_batch_package_energy_is_refused() -> None:
    """CPU čas dávky nesmí být záporný."""
    with pytest.raises(ValidationError, match="cpu_package_joules"):
        BatchThroughput(notes=1, seconds=0.1, cpu_seconds=0.0, cpu_package_joules=-1.0)


def test_inference_requires_positive_threads() -> None:
    """Nula vláken není měřitelná konfigurace inference."""
    costs = inference_costs((), ()).model_dump() | {"threads": 0}
    with pytest.raises(ValidationError, match="threads"):
        InferenceCosts.model_validate(costs)


def test_cold_start_requires_hardware_gpus() -> None:
    """Okno studeného startu musí měřit právě zařízení hardwaru."""
    costs = inference_costs((), ()).model_dump()
    costs["cold_start"]["gpu"]["devices"] = (gpu_usage().model_dump(),)
    with pytest.raises(ValidationError, match="zařízení"):
        InferenceCosts.model_validate(costs)


@pytest.mark.parametrize(
    ("section", "field", "value"),
    [
        ("size", "file_bytes", 0),
        ("size", "parameters", 0),
        ("cold_start", "load_seconds", -1.0),
        ("cold_start", "first_call_seconds", -1.0),
    ],
)
def test_inference_requires_valid_size_and_cold_start(
    section: str, field: str, value: float
) -> None:
    """Velikost i počet parametrů jsou kladné, časy studeného startu nezáporné."""
    costs = inference_costs((), ()).model_dump()
    costs[section][field] = value
    with pytest.raises(ValidationError, match=field):
        InferenceCosts.model_validate(costs)


@pytest.mark.parametrize("device", [None, "gpu"])
def test_inference_requires_valid_device(device: str | None) -> None:
    """Zařízení je povinné a připouští jen CPU nebo CUDA."""
    costs = inference_costs((), ()).model_dump(exclude={"device"})
    if device is not None:
        costs["device"] = device
    with pytest.raises(ValidationError, match="device"):
        InferenceCosts.model_validate(costs)
