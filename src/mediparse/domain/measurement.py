"""Měření celého kroku a veličiny odvozené z okna CPU a GPU."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Final

from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from mediparse.domain.costs import BatchThroughput, GpuMeasurement


JOULES_PER_KWH: Final = 3.6e6


class StepBenchmark(BaseModel):
    """Čas a špičková paměť celého kroku Snakemake."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    seconds: Annotated[float, Field(ge=0)]
    cpu_seconds: Annotated[float, Field(ge=0)] | None
    max_rss_mb: Annotated[float, Field(ge=0)] | None


def gpu_hours(gpu: GpuMeasurement) -> float:
    """Vrátí počet hodin zařízení za společné okno měření.

    Returns:
        Hodiny zařízení; bez GPU nula.
    """
    return gpu.seconds * len(gpu.devices) / 3600


def gpu_energy_joules(gpu: GpuMeasurement) -> float | None:
    """Sečte energii zařízení, pokud ji všechna změřila.

    Returns:
        Součet v joulech, bez GPU 0,0; při chybějícím čítači None.
    """
    energies = [usage.energy_joules for usage in gpu.devices]
    return (
        None
        if None in energies
        else sum((energy for energy in energies if energy is not None), 0.0)
    )


def gpu_memory_added_bytes(gpu: GpuMeasurement) -> int | None:
    """Vrátí největší přírůstek paměti přes zařízení, bez GPU nezměřeno.

    Returns:
        Největší přírůstek v bajtech, bez GPU None.
    """
    # Odečítáme klid; váhy načtené před oknem měření v tomto čísle nejsou.
    return max(
        (
            usage.memory_used_peak_bytes - usage.memory_used_start_bytes
            for usage in gpu.devices
        ),
        default=None,
    )


def throughput(batch: BatchThroughput) -> float | None:
    """Vrátí zprávy za sekundu, pokud má okno nenulovou délku.

    Returns:
        Propustnost v počtu zpráv za sekundu, při nulovém okně None.
    """
    return batch.notes / batch.seconds if batch.seconds else None


def gpu_energy_kwh(gpu: GpuMeasurement) -> float | None:
    """Převede součet energie GPU z joulů na kilowatthodiny.

    Returns:
        Energie v kWh; při chybějícím čítači None.
    """
    joules = gpu_energy_joules(gpu)
    return None if joules is None else joules / JOULES_PER_KWH
