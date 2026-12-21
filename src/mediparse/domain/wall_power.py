"""Kontrola odhadu energie proti přírůstku příkonu ze zásuvky."""

from __future__ import annotations

from statistics import mean
from typing import TYPE_CHECKING, Annotated, Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from mediparse.domain.digest import Sha256
from mediparse.domain.environment import Environment, Hardware
from mediparse.domain.identity import Fold, RowId
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.representation import Device
from mediparse.domain.seed import Seed

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mediparse.domain.total_cost import CostModel


class PowerPlan(BaseModel):
    """Pevný plán ustálení, odečtů a opakování zátěže."""

    model_config = ConfigDict(
        frozen=True, strict=True, extra="forbid", allow_inf_nan=False
    )

    settle_seconds: Annotated[float, Field(ge=0)]
    readings: Annotated[int, Field(ge=1)]
    interval_seconds: Annotated[float, Field(gt=0)]
    repeats: Annotated[int, Field(ge=1)]
    batch_notes: Annotated[int, Field(ge=1)]
    seed: Seed


POWER_PLAN: Final = PowerPlan(
    settle_seconds=60.0,
    readings=10,
    interval_seconds=6.0,
    repeats=3,
    batch_notes=512,
    seed=0,
)


class PowerWindow(BaseModel):
    """Odečty a měření procesu po ustálení jednoho okna."""

    model_config = ConfigDict(
        frozen=True, strict=True, extra="forbid", allow_inf_nan=False
    )

    seconds: Annotated[float, Field(gt=0)]
    cpu_seconds: Annotated[float, Field(ge=0)]
    gpu_joules: Annotated[float, Field(ge=0)] | None
    watts: Annotated[tuple[Annotated[float, Field(gt=0)], ...], Field(min_length=1)]


class NetPower(BaseModel):
    """Přírůstek příkonu nad sousedním klidem v zásuvce a odhadu."""

    model_config = ConfigDict(
        frozen=True, strict=True, extra="forbid", allow_inf_nan=False
    )

    wall_watts: float
    estimated_watts: float


def net_power(  # ruff: ignore[too-many-arguments]
    before: PowerWindow,
    load: PowerWindow,
    after: PowerWindow,
    *,
    device: Device,
    cost_model: CostModel,
    cpu_model: str,
) -> NetPower:
    """Srovná přírůstky nad průměrem sousedních klidů.

    U CPU se NVML nepřičítá: kolísání klidu karty převyšuje odhad klasiky.
    CPU čas klidu se neodečítá, odhad počítá celý proces.

    Returns:
        Přírůstky ve wattech.

    Raises:
        InvalidInputError: Chybí odhad CPU nebo na CUDA měření energie GPU.
    """
    gpu_joules = 0.0
    gpu_watts = 0.0
    if device == "cuda":
        gpu_joules = _measured_gpu_joules(load)
        gpu_watts = mean(
            _measured_gpu_joules(window) / window.seconds for window in (before, after)
        )
    cpu_joules = cost_model.estimated_cpu_joules(cpu_model, load.cpu_seconds)
    if cpu_joules is None:
        msg = "Model nákladů neobsahuje odhad pro procesor."
        raise InvalidInputError(msg)
    energy = cpu_joules + gpu_joules
    return NetPower(
        wall_watts=mean(load.watts) - mean((mean(before.watts), mean(after.watts))),
        estimated_watts=energy / load.seconds - gpu_watts,
    )


def _measured_gpu_joules(window: PowerWindow) -> float:
    if window.gpu_joules is None:
        msg = "Pro CUDA je nutné měření energie GPU ve všech oknech."
        raise InvalidInputError(msg)
    return window.gpu_joules


def deviation_ratio(net: Sequence[NetPower]) -> float:
    """Vydělí průměr přírůstků ze zásuvky průměrem odhadů.

    Returns:
        Poměr průměrných příkonů přes opakování.

    Raises:
        InvalidInputError: Chybí opakování nebo průměrný odhad není kladný.
    """
    if not net or mean(item.estimated_watts for item in net) <= 0:
        msg = "Poměr odchylky vyžaduje kladný průměrný odhad příkonu."
        raise InvalidInputError(msg)
    return mean(item.wall_watts for item in net) / mean(
        item.estimated_watts for item in net
    )


class WallPower(BaseModel):
    """Veřejné odečty, srovnání a provenance kontroly wattmetrem."""

    model_config = ConfigDict(
        frozen=True, strict=True, extra="forbid", allow_inf_nan=False
    )

    row_id: RowId
    fold: Fold
    device: Device
    threads: Annotated[int, Field(ge=1)]
    meter: Literal["Solight DT26, ±2 %"] = "Solight DT26, ±2 %"
    plan: PowerPlan
    cpu_watts_per_core: Annotated[float, Field(gt=0)]
    idle: tuple[PowerWindow, ...]
    load: tuple[PowerWindow, ...]
    net: tuple[NetPower, ...]
    deviation_ratio: float
    hardware: Hardware
    environment: Environment
    training_manifest_sha256: Sha256
    model_files_sha256: Sha256
    predictions_sha256: Sha256
    dataset_sha256: Sha256
    lemmas_sha256: Sha256 | None
    decision_rule_sha256: Sha256
    cost_model_sha256: Sha256

    @model_validator(mode="after")
    def _window_counts(self) -> Self:
        if len(self.idle) != len(self.load) + 1 or len(self.net) != len(self.load):
            msg = (
                "Klidů musí být o jeden více než zátěží a přírůstků stejně jako zátěží."
            )
            raise ValueError(msg)
        return self
