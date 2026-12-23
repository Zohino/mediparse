"""Plán převzorkování a interval odhadu."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, PositiveInt

from mediparse.domain.seed import Seed


class BootstrapPlan(BaseModel):
    """Parametry percentilového bootstrapu."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    resamples: PositiveInt
    confidence: Annotated[float, Field(gt=0, lt=1)]
    seed: Seed


@dataclass(frozen=True)
class Interval:
    """Dolní a horní mez intervalu."""

    low: float
    high: float


@dataclass(frozen=True)
class PairedIntervals:
    """Párové intervaly výchozího a kandidátního odhadu a jejich rozdílu."""

    baseline: Interval
    candidate: Interval
    difference: Interval
