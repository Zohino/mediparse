"""Veřejná měření celé cesty extrakce a řádky nákladů."""

from dataclasses import dataclass
from typing import Annotated, Final

from pydantic import BaseModel, ConfigDict, Field

from mediparse.domain.costs import (
    BatchThroughput,
    ColdStart,
    GpuMeasurement,
    Latency,
    LatencyPlan,
)
from mediparse.domain.digest import Sha256
from mediparse.domain.environment import Environment, Hardware
from mediparse.domain.representation import Device

# Čtení RAPL trvá asi 0,3 s a zkreslilo by několikasekundovou dávku pravidel.
MINIMUM_WINDOW_SECONDS: Final = 60.0


class ExtractionCosts(BaseModel):
    """Náklady cesty se strojem a původem, bez textů a identifikátorů."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    method: str
    device: Device
    threads: Annotated[int, Field(ge=1)]
    plan: LatencyPlan
    minimum_window_seconds: float
    notes_per_batch: int | None
    sentence_batch: int | None
    single_note_sentence_batch: int | None
    cold_start: ColdStart
    latency: Latency
    batch: BatchThroughput
    gpu: GpuMeasurement
    hardware: Hardware
    environment: Environment
    cohort_sha256: Sha256
    configs_sha256: dict[str, Sha256]
    protocol_sha256: Sha256
    slots_manifest_sha256: Sha256
    mentions_manifest_sha256: Sha256 | None


@dataclass(frozen=True)
class ExtractionCostRow:
    """Řádek srovnání provozu v základní ceně elektřiny."""

    method: str
    device: Device
    latency_p50_seconds: float
    latency_p95_seconds: float
    notes_per_second: float | None
    joules_per_note: float | None
    cost_czk_per_note: float | None
    costs_sha256: str
    cost_model_sha256: str
