"""Odvozené veličiny měření podle ručního výpočtu."""

import math

import pytest

from mediparse.domain.costs import BatchThroughput, ColdStart, GpuMeasurement
from mediparse.domain.environment import GpuDevice
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.measurement import (
    cold_start_seconds,
    gpu_energy_joules,
    gpu_energy_kwh,
    gpu_hours,
    gpu_memory_added_bytes,
    gpu_memory_with_model_bytes,
    package_energy_joules,
    throughput,
)
from tests.manifest_support import gpu_usage, inference_costs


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
        throughput(
            BatchThroughput(
                notes=1000, seconds=seconds, cpu_seconds=1.0, cpu_package_joules=None
            )
        )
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


@pytest.mark.parametrize(
    ("indices", "expected"), [((0,), 800), ((1,), 900), ((0, 1), 900), ((), None)]
)
def test_gpu_memory_with_model_includes_weights(
    indices: tuple[int, ...], expected: int | None
) -> None:
    """A má 900 - 100 = 800, B 1200 - 300 = 900; maxima se berou po zařízeních."""
    devices = [GpuDevice(name=name, memory_total_bytes=2000) for name in ("A", "B")]
    cold = tuple(
        gpu_usage(peak=peak, start=start, device=device)
        for device, start, peak in zip(devices, (100, 300), (600, 1200), strict=True)
    )
    batch = tuple(
        gpu_usage(peak=peak, start=start, device=device)
        for device, start, peak in zip(devices, (550, 700), (900, 900), strict=True)
    )
    costs = inference_costs(
        tuple(devices[i] for i in indices), tuple(batch[i] for i in indices)
    )
    costs = costs.model_copy(
        update={
            "cold_start": ColdStart(
                load_seconds=2.0,
                first_call_seconds=0.25,
                gpu=GpuMeasurement(
                    seconds=1.0, devices=tuple(cold[i] for i in indices)
                ),
            )
        }
    )
    assert gpu_memory_with_model_bytes(costs) == expected


def test_cold_start_is_load_plus_first_call() -> None:
    """Načtení 2,0 s a první volání 0,25 s dávají 2,25 s."""
    assert cold_start_seconds(
        ColdStart(
            load_seconds=2.0,
            first_call_seconds=0.25,
            gpu=GpuMeasurement(seconds=0.0, devices=()),
        )
    ) == pytest.approx(2.25, abs=0.0, rel=0.0)


@pytest.mark.parametrize(
    ("started", "finished", "expected"),
    [(2000.0, 2300.0, 300.0), (None, None, None)],
)
def test_package_energy_joules(
    started: float | None, finished: float | None, expected: float | None
) -> None:
    """Rozdíl čítače je energie okna; dva chybějící odečty znamenají nezměřeno."""
    assert package_energy_joules(started, finished) == expected


@pytest.mark.parametrize(
    ("started", "finished"),
    [
        (2000.0, None),
        (None, 2300.0),
        (2300.0, 2000.0),
        (math.nan, 1.0),
        (1.0, math.inf),
    ],
)
def test_package_energy_rejects_invalid_window(
    started: float | None, finished: float | None
) -> None:
    """Zmizení, pokles ani nekonečná hodnota čítače nejsou platným měřením."""
    with pytest.raises(InvalidInputError):
        package_energy_joules(started, finished)
