"""Společný postup měření studeného startu, dávky a latence."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mediparse.domain.costs import BatchThroughput, ColdStart, latency
from mediparse.domain.measurement import package_energy_joules

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from random import Random

    from mediparse.application.ports.experiment import (
        Clock,
        CpuPackageEnergy,
        HardwareObservation,
        HardwareObserver,
        MeasurementThreads,
    )
    from mediparse.domain.costs import Latency, LatencyPlan

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CostMeasurement:
    """Měření stejným protokolem pro klasifikaci i extrakci."""

    clock: Clock
    plan: LatencyPlan
    hardware: HardwareObserver
    package_energy: CpuPackageEnergy
    threads: MeasurementThreads
    thread_count: int
    random_source: Callable[[int], Random]

    def cold_start[M, T](
        self, load: Callable[[], M], call: Callable[[M, T], object], item: T
    ) -> tuple[M, ColdStart]:
        """Změří načtení a první volání bez importů.

        Returns:
            Načtená cesta a časy s pozorováním GPU.
        """
        with self.hardware.observe() as observed:
            started = self.clock.now()
            model = load()
            loaded = self.clock.now()
            # Načtení sítě nastaví torch jedno vlákno; dřívější limit by se přepsal.
            with self.threads.limit(self.thread_count):
                called = self.clock.now()
                call(model, item)
                answered = self.clock.now()
        return model, ColdStart(
            load_seconds=loaded - started,
            first_call_seconds=answered - called,
            gpu=observed.measurement(),
        )

    def warm[T](
        self,
        process: Callable[[Sequence[T]], object],
        items: Sequence[T],
        *,
        minimum_seconds: float = 0.0,
    ) -> tuple[Latency, BatchThroughput, HardwareObservation]:
        """Zahřeje cestu a změří opakovanou dávku i jednotlivé zprávy.

        Returns:
            Latence, průchodnost a dokončené pozorování hardwaru.
        """
        with self.threads.limit(self.thread_count):
            # Dávka i jednotlivé zprávy měří ustálený provoz bez prvních alokací a cache.
            for index in range(self.plan.warmup):
                process([items[index % len(items)]])
            # Čítač pouzdra uvnitř okna NVML sdílí hranice CPU a GPU;
            # vně hodin dávky jeho čtení nezvětšuje čas dávky.
            with self.hardware.observe() as observed:
                energy_started = self.package_energy.read_joules()
                started = self.clock.now()
                passes = 0
                finished = started
                while passes == 0 or finished - started < minimum_seconds:
                    process(items)
                    passes += 1
                    finished = self.clock.now()
                energy_finished = self.package_energy.read_joules()
            batch = BatchThroughput(
                notes=len(items) * passes,
                seconds=finished - started,
                cpu_package_joules=package_energy_joules(
                    energy_started, energy_finished
                ),
            )
            if batch.cpu_package_joules is None:
                logger.warning(
                    "Energie pouzdra CPU nezměřena: čítač RAPL na tomto stroji není."
                )
            measured_latency = self._measure_latency(process, items)
        return measured_latency, batch, observed

    def _measure_latency[T](
        self, process: Callable[[Sequence[T]], object], items: Sequence[T]
    ) -> Latency:
        durations = []
        # Pro provoz po jedné zprávě měříme dávku 1; celá dávka má vlastní propustnost.
        for item in self.sample(items, self.plan.samples, self.plan.seed):
            started = self.clock.now()
            process([item])
            durations.append(self.clock.now() - started)
        return latency(durations)

    def sample[T](self, items: Sequence[T], count: int, seed: int) -> list[T]:
        """Vybere náhodný vzorek bez opakování.

        Returns:
            Nejvýše count prvků.
        """
        return self.random_source(seed).sample(items, min(count, len(items)))
