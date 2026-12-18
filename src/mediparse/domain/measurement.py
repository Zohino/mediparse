"""Měření celého kroku a veličiny odvozené z okna CPU a GPU."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated

from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from mediparse.domain.costs import BatchThroughput, GpuMeasurement


class StepBenchmark(BaseModel):
    """Čas a špičková paměť celého kroku Snakemake."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    seconds: Annotated[float, Field(ge=0)]
    cpu_seconds: Annotated[float, Field(ge=0)] | None
    max_rss_mb: Annotated[float, Field(ge=0)] | None


def gpu_hours(gpu: GpuMeasurement) -> float:
    """Vrátí počet hodin zařízení za společné okno měření.

    Returns:
        Vrátí počet hodin zařízení za společné okno měření.
    """
    return gpu.seconds * len(gpu.devices) / 3600


def gpu_energy_joules(gpu: GpuMeasurement) -> float | None:
    """Sečte energii zařízení, pokud ji všechna změřila.

    Returns:
        Sečte energii zařízení, pokud ji všechna změřila.
    """
    energies = [usage.energy_joules for usage in gpu.devices]
    return None if None in energies else sum(e for e in energies if e is not None)


def gpu_memory_added_bytes(gpu: GpuMeasurement) -> int | None:
    """Vrátí největší přírůstek paměti přes zařízení, bez GPU nezměřeno.

    Returns:
        Vrátí největší přírůstek paměti přes zařízení, bez GPU nezměřeno.
    """
    # Odečítáme klid; váhy načtené před oknem měření v tomto čísle nejsou.
    return max(
        (u.memory_used_peak_bytes - u.memory_used_start_bytes for u in gpu.devices),
        default=None,
    )


def throughput(batch: BatchThroughput) -> float | None:
    """Vrátí zprávy za sekundu, pokud má okno nenulovou délku.

    Returns:
        Vrátí zprávy za sekundu, pokud má okno nenulovou délku.
    """
    return batch.notes / batch.seconds if batch.seconds else None
