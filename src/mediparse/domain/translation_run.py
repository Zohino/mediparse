"""Běhy překladu a měření spotřeby dávek."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Annotated, Final

from pydantic import BaseModel, ConfigDict, Field, PositiveInt

from mediparse.domain.digest import Sha256
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.translation_plan import Filling

if TYPE_CHECKING:
    from collections.abc import Sequence

UNKNOWN_BATCH_RUN: Final = "neznámý běh dávky"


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


class TranslationUsage(BaseModel):
    """Spotřeba všech běhů a dávek pracovního adresáře; dolní mez času GPU."""

    model_config = ConfigDict(
        frozen=True, strict=True, extra="forbid", allow_inf_nan=False
    )

    load_gpu_hours: float
    translate_gpu_hours: float
    gpu_hours: float
    prompt_tokens: int
    output_tokens: int


def ensure_known_runs(
    runs: Sequence[TranslationRunLine], batches: Sequence[TranslationBatch]
) -> None:
    """Ověří, že každá dávka odkazuje na zaznamenaný běh.

    Raises:
        InvalidInputError: Dávka odkazuje na neznámý běh.
    """
    known = {run.started for run in runs}
    if any(batch.run not in known for batch in batches):
        raise InvalidInputError(UNKNOWN_BATCH_RUN)


def translation_usage(
    runs: Sequence[TranslationRunLine], batches: Sequence[TranslationBatch]
) -> TranslationUsage:
    """Sečte spotřebu včetně přepsaných výstupů.

    Returns:
        Doba načítání a překladu v GPU-hodinách a počty tokenů.

    Raises:
        InvalidInputError: Dávka odkazuje na neznámý běh.
    """
    ensure_known_runs(runs, batches)
    load = sum(run.loaded_seconds for run in runs) / 3600
    translate = sum(batch.seconds for batch in batches) / 3600
    return TranslationUsage(
        load_gpu_hours=load,
        translate_gpu_hours=translate,
        gpu_hours=load + translate,
        prompt_tokens=sum(batch.prompt_tokens for batch in batches),
        output_tokens=sum(batch.output_tokens for batch in batches),
    )
