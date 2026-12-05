"""Sdílené parametry maskování, dekódování a plnění překladu."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, PositiveInt

from mediparse.domain.digest import CommitSha

type Filling = Literal["fixed", "continuous"]

type Masking = Literal["[[n]]"]


class Decoding(BaseModel):
    """Dekódování překladu: teplota a tokeny, které generování ukončují."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    temperature: float
    stop_token_ids: tuple[int, ...]


class PlanHeader(BaseModel):
    """Společná hlavička plánu překladu JSON Lines."""

    model_config = ConfigDict(
        frozen=True, strict=True, extra="forbid", hide_input_in_errors=True
    )

    model: str
    revision: CommitSha
    dtype: str
    window: PositiveInt
    max_model_len: PositiveInt
    decoding: Decoding
    masking: Masking
