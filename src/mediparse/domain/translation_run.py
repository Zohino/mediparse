"""Běhy překladu a měření spotřeby dávek."""

from datetime import datetime
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, PositiveInt

from mediparse.domain.digest import Sha256
from mediparse.domain.translation_plan import Filling


class TranslationRunLine(BaseModel):
    """Běh vLLM s měřením načtení a konfigurací zařízení."""

    model_config = ConfigDict(
        frozen=True, strict=True, extra="forbid", allow_inf_nan=False
    )

    started: datetime
    requests_sha256: Sha256
    script_sha256: Sha256
    gpu: str
    capability: str
    cuda: str
    packages: dict[str, str]
    batch: PositiveInt
    filling: Filling
    loaded_seconds: Annotated[float, Field(ge=0)]
    memory_used_gb: Annotated[float, Field(ge=0)]
    kv_cache_tokens: int | None
    kv_cache_max_concurrency: float | None
    max_num_seqs: PositiveInt
    max_num_batched_tokens: PositiveInt


class TranslationBatch(BaseModel):
    """Čas a tokeny jedné skupiny zápisu bez identifikátorů zpráv.

    Skupinou je pevná dávka nebo skupina hotových požadavků.
    """

    model_config = ConfigDict(
        frozen=True, strict=True, extra="forbid", allow_inf_nan=False
    )

    run: datetime
    requests: PositiveInt
    seconds: Annotated[float, Field(ge=0)]
    prompt_tokens: Annotated[int, Field(ge=0)]
    output_tokens: Annotated[int, Field(ge=0)]
    truncated: Annotated[int, Field(ge=0)]
