"""Odvozené veličiny měření podle ručního výpočtu."""

import pytest

from mediparse.domain.costs import BatchThroughput, GpuMeasurement
from mediparse.domain.measurement import (
    gpu_energy_joules,
    gpu_energy_kwh,
    gpu_hours,
    gpu_memory_added_bytes,
    throughput,
)
from tests.manifest_support import gpu_usage


def test_gpu_hours_and_energy() -> None:
    """Dvě zařízení po dvě hodiny dají čtyři GPU-h a celkem jednu kWh."""
    gpu = GpuMeasurement(seconds=7200, devices=(gpu_usage(1.8e6), gpu_usage(1.8e6)))
    assert gpu_hours(gpu) == pytest.approx(4.0)
    assert gpu_energy_joules(gpu) == pytest.approx(3.6e6)
    assert (
        gpu_energy_joules(gpu.model_copy(update={"devices": (gpu_usage(None),)}))
        is None
    )
    empty = GpuMeasurement(seconds=7200, devices=())
    assert gpu_hours(empty) == pytest.approx(0.0)
    assert gpu_energy_joules(empty) == pytest.approx(0.0)
    assert gpu_memory_added_bytes(empty) is None


def test_gpu_memory_subtracts_idle_and_takes_largest_device() -> None:
    """Přírůstky 2000 a 4500 bajtů dávají maximum 4500."""
    devices = tuple(
        gpu_usage().model_copy(
            update={"memory_used_start_bytes": start, "memory_used_peak_bytes": peak}
        )
        for start, peak in ((1000, 3000), (500, 5000))
    )
    assert gpu_memory_added_bytes(GpuMeasurement(seconds=1, devices=devices)) == 4500
    assert (
        gpu_memory_added_bytes(
            GpuMeasurement(seconds=1, devices=(gpu_usage(peak=100),))
        )
        == 0
    )


@pytest.mark.parametrize(("seconds", "expected"), [(4.0, 250.0), (0.0, None)])
def test_throughput(seconds: float, expected: float | None) -> None:
    """Nulové okno neumožňuje spočítat propustnost."""
    assert (
        throughput(BatchThroughput(notes=1000, seconds=seconds, cpu_seconds=1.0))
        == expected
    )


def test_gpu_energy_in_kwh_preserves_missing_counter() -> None:
    """Dvakrát 1,8 MJ je jedna kWh; chybějící čítač se nezapočte jako nula."""
    gpu = GpuMeasurement(seconds=7200, devices=(gpu_usage(1.8e6), gpu_usage(1.8e6)))
    assert gpu_energy_kwh(gpu) == pytest.approx(1.0)
    assert (
        gpu_energy_kwh(
            gpu.model_copy(update={"devices": (gpu_usage(1.8e6), gpu_usage(None))})
        )
        is None
    )
