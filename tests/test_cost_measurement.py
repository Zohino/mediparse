"""Ruční orákulum opakovaného energetického okna."""

from contextlib import nullcontext
from random import Random
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from mediparse.application.cost_measurement import CostMeasurement
from mediparse.domain.costs import GpuMeasurement, GpuUsage, LatencyPlan
from mediparse.domain.environment import GpuDevice
from mediparse.domain.measurement_protocol import joules_per_note


@pytest.mark.parametrize("rapl", [True, False])
def test_batch_repeats_until_minimum_window(*, rapl: bool) -> None:
    """Tři průchody třemi zprávami: (90 + 18) / 9 = 12 J na zprávu."""
    gpu = GpuMeasurement(
        seconds=2.7,
        devices=(
            GpuUsage(
                device=GpuDevice(name="synthetic", memory_total_bytes=100),
                energy_joules=18.0,
                memory_used_start_bytes=0,
                memory_used_peak_bytes=0,
            ),
        ),
    )
    observed = SimpleNamespace(measurement=lambda: gpu)
    process = Mock()
    measurement = CostMeasurement(
        clock=Mock(now=Mock(side_effect=[0.0, 0.9, 1.8, 2.7, 3.0, 3.1])),
        plan=LatencyPlan(warmup=0, samples=1, seed=0),
        hardware=Mock(observe=lambda: nullcontext(observed)),
        package_energy=Mock(
            read_joules=Mock(side_effect=[1000.0, 1090.0] if rapl else [None, None])
        ),
        threads=Mock(limit=lambda _: nullcontext()),
        thread_count=1,
        random_source=Random,
    )
    _, batch, result = measurement.warm(process, [1, 2, 3], minimum_seconds=2.0)
    assert batch.notes == 9
    assert batch.seconds == pytest.approx(2.7, rel=0, abs=0)
    assert process.call_args_list[:3] == [(([1, 2, 3],),)] * 3
    assert joules_per_note(batch, result.measurement()) == (12.0 if rapl else None)
