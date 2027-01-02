"""Agregované náklady inference a percentil metodou nejbližšího pořadí."""

from __future__ import annotations

from math import ceil
from typing import TYPE_CHECKING, Annotated, Final, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from mediparse.domain.digest import Sha256
from mediparse.domain.environment import GpuDevice, Hardware
from mediparse.domain.representation import Device
from mediparse.domain.seed import Seed

if TYPE_CHECKING:
    from collections.abc import Sequence

PERCENT_SCALE: Final = 100


class LatencyPlan(BaseModel):
    """Počet zahřívacích volání a nejvýše měřených zpráv."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    warmup: Annotated[int, Field(ge=0)]
    samples: Annotated[int, Field(ge=1)]
    seed: Seed


class Latency(BaseModel):
    """Latence jednotlivých zpráv v sekundách po zahřátí modelu."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    samples: Annotated[int, Field(ge=1)]
    p50_seconds: Annotated[float, Field(ge=0)]
    p95_seconds: Annotated[float, Field(ge=0)]


class BatchThroughput(BaseModel):
    """Počet zpráv dávky, její čas a energie pouzdra CPU za okno."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    notes: Annotated[int, Field(ge=1)]
    seconds: Annotated[float, Field(ge=0)]
    cpu_package_joules: Annotated[float, Field(ge=0)] | None


class GpuUsage(BaseModel):
    """Energie a paměť celého zařízení za okno měření, včetně výchozího stavu."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    device: GpuDevice
    energy_joules: Annotated[float, Field(ge=0)] | None
    memory_used_start_bytes: Annotated[int, Field(ge=0)]
    memory_used_peak_bytes: Annotated[int, Field(ge=0)]

    @model_validator(mode="after")
    def _peak_covers_start(self) -> Self:
        if self.memory_used_peak_bytes < self.memory_used_start_bytes:
            msg = "Paměťová špička nesmí být menší než na začátku měření."
            raise ValueError(msg)
        return self


class GpuMeasurement(BaseModel):
    """Délka okna a měření zařízení v pořadí viditelnosti."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    seconds: Annotated[float, Field(ge=0)]
    devices: tuple[GpuUsage, ...]


class TrainingCosts(BaseModel):
    """Měření GPU během tréninku po přípravě vstupů a adaptérů, mimo manifest."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    training_manifest_sha256: Sha256
    gpu: GpuMeasurement


class ModelSize(BaseModel):
    """Velikost uložených souborů a počet naučených čísel pro skórování."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    file_bytes: Annotated[int, Field(ge=1)]
    parameters: Annotated[int, Field(ge=1)]


class ColdStart(BaseModel):
    """Načtení modelu a první volání s vlastním oknem GPU, bez importů."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    load_seconds: Annotated[float, Field(ge=0)]
    first_call_seconds: Annotated[float, Field(ge=0)]
    gpu: GpuMeasurement


class InferenceCosts(BaseModel):
    """Velikost, studený start a zahřátá inference se strojem, bez textu a identifikátorů."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    training_manifest_sha256: Sha256
    device: Device
    threads: Annotated[
        int,
        Field(
            ge=1,
            description="Strop vláken BLAS/OpenMP/torch v měřené fázi; knihovny s vlastním počtem vláken (LightGBM n_jobs) ho nepřebírají.",
        ),
    ]
    plan: LatencyPlan
    size: ModelSize
    cold_start: ColdStart
    latency: Latency
    batch: BatchThroughput = Field(
        description="Dávka celého foldu; u lemmatizovaného řádku vzorek zpráv pro latenci."
    )
    hardware: Hardware
    gpu: GpuMeasurement

    @model_validator(mode="after")
    def _measurement_matches_hardware(self) -> Self:
        for gpu in (self.cold_start.gpu, self.gpu):
            if tuple(usage.device for usage in gpu.devices) != self.hardware.gpus:
                msg = "Měřená zařízení musí odpovídat GPU hardwaru ve stejném pořadí."
                raise ValueError(msg)
        return self


def nearest_rank(values: Sequence[float], percent: float) -> float:
    """Vybere ceil(percent * n / 100)-tou nejmenší hodnotu bez interpolace.

    Returns:
        Skutečná vstupní hodnota na příslušném pořadí.

    Raises:
        ValueError: Vstup je prázdný nebo percent není v (0, 100].
    """
    if not values or not 0 < percent <= PERCENT_SCALE:
        msg = "Percentil vyžaduje neprázdný vstup a percent v (0, 100]."
        raise ValueError(msg)
    return sorted(values)[ceil(percent * len(values) / PERCENT_SCALE) - 1]


def latency(durations: Sequence[float]) -> Latency:
    """Shrne měřené doby do počtu vzorků a percentilů p50 a p95.

    Returns:
        Agregát latencí v sekundách.
    """
    return Latency(
        samples=len(durations),
        p50_seconds=nearest_rank(durations, 50),
        p95_seconds=nearest_rank(durations, 95),
    )
