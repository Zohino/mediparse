"""Sdílené parametry maskování, dekódování a plnění překladu."""

from typing import Literal

from pydantic import BaseModel, ConfigDict

type Filling = Literal["fixed", "continuous"]

type Masking = Literal["[[n]]"]


class Decoding(BaseModel):
    """Dekódování překladu: teplota a tokeny, které generování ukončují."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    temperature: float
    stop_token_ids: tuple[int, ...]
