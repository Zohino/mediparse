"""Měření celého kroku a veličiny odvozené z okna CPU a GPU."""

from __future__ import annotations

from collections import Counter
from math import isfinite
from typing import TYPE_CHECKING, Annotated, Final

from pydantic import BaseModel, ConfigDict, Field

from mediparse.domain.inputs import InvalidInputError

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mediparse.domain.costs import (
        BatchThroughput,
        ColdStart,
        GpuMeasurement,
        InferenceCosts,
    )
    from mediparse.domain.environment import Hardware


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


def joules_to_kwh(joules: float | None) -> float | None:
    """Převede jouly na kilowatthodiny a zachová nezměřeno.

    Returns:
        Energie v kWh nebo None.
    """
    return None if joules is None else joules / JOULES_PER_KWH


def gpu_energy_kwh(gpu: GpuMeasurement) -> float | None:
    """Převede součet energie GPU z joulů na kilowatthodiny.

    Returns:
        Energie v kWh; při chybějícím čítači None.
    """
    return joules_to_kwh(gpu_energy_joules(gpu))


def describe_machines(hardware: Sequence[Hardware]) -> str:
    """Popíše unikátní stroje s GPU seskupenými podle jména.

    Returns:
        Seřazené unikátní popisy CPU s počty jednotlivých GPU.
    """
    machines = set()
    for machine in hardware:
        counts = Counter(gpu.name for gpu in machine.gpus)
        devices = [f"{count}\u00d7 {name}" for name, count in sorted(counts.items())]
        machines.add(", ".join([machine.cpu_model, *devices]))
    return "; ".join(sorted(machines))


def cold_start_seconds(cold_start: ColdStart) -> float:
    """Sečte dobu načtení a prvního volání.

    Returns:
        Studený start v sekundách bez zapnutí limitu vláken.
    """
    return cold_start.load_seconds + cold_start.first_call_seconds


def gpu_memory_with_model_bytes(costs: InferenceCosts) -> int | None:
    """Vrátí největší přírůstek GPU včetně vah přes obě okna inference.

    Returns:
        Maximum po zařízeních v bajtech, bez GPU None.
    """
    # Váhy jsou v základu dávky; odečítáme proto stav před načtením modelu.
    return max(
        (
            max(cold.memory_used_peak_bytes, batch.memory_used_peak_bytes)
            - cold.memory_used_start_bytes
            for cold, batch in zip(
                costs.cold_start.gpu.devices, costs.gpu.devices, strict=True
            )
        ),
        default=None,
    )


def package_energy_joules(
    started: float | None, finished: float | None
) -> float | None:
    """Určí energii pouzdra CPU z rozdílu kumulativního čítače.

    Returns:
        Energie okna v joulech, při dvou chybějících odečtech None.

    Raises:
        InvalidInputError: Čítač zmizel, klesl nebo nemá konečnou hodnotu.
    """
    if started is None and finished is None:
        return None
    if started is None or finished is None:
        msg = "Čítač RAPL zmizel během okna."
        raise InvalidInputError(msg)
    if not (isfinite(started) and isfinite(finished) and finished >= started):
        msg = "Čítač RAPL musí být konečný a nesmí klesat."
        raise InvalidInputError(msg)
    return finished - started
