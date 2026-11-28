"""Měření pilotu překladu a invarianty srovnání velikostí dávky."""

from __future__ import annotations

from collections import Counter
from datetime import datetime
from typing import TYPE_CHECKING, Annotated

from pydantic import BaseModel, ConfigDict, Field, PositiveInt

from mediparse.domain.costs import nearest_rank
from mediparse.domain.digest import CommitSha, Sha256
from mediparse.domain.inputs import InvalidInputError

if TYPE_CHECKING:
    from collections.abc import Sequence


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
    loaded_seconds: Annotated[float, Field(ge=0)]
    memory_used_gb: Annotated[float, Field(ge=0)]
    kv_cache_tokens: int | None
    kv_cache_max_concurrency: float | None
    max_num_seqs: PositiveInt
    max_num_batched_tokens: PositiveInt


class TranslationBatch(BaseModel):
    """Čas a tokeny jedné dokončené dávky bez identifikátorů zpráv."""

    model_config = ConfigDict(
        frozen=True, strict=True, extra="forbid", allow_inf_nan=False
    )

    run: datetime
    requests: PositiveInt
    seconds: Annotated[float, Field(ge=0)]
    prompt_tokens: Annotated[int, Field(ge=0)]
    output_tokens: Annotated[int, Field(ge=0)]
    truncated: Annotated[int, Field(ge=0)]


class PilotWorkdir(BaseModel):
    """Vstupy a měření jednoho pracovního adresáře pilotu."""

    model_config = ConfigDict(
        frozen=True, strict=True, extra="forbid", allow_inf_nan=False
    )

    requests_sha256: Sha256
    model: str
    revision: CommitSha
    window: PositiveInt
    note_ids: tuple[str, ...]
    runs: tuple[TranslationRunLine, ...]
    batches: tuple[TranslationBatch, ...]


class TranslationPilotRow(BaseModel):
    """Veřejné agregáty jednoho adresáře pilotu v pořadí sloupců tabulky."""

    model_config = ConfigDict(
        frozen=True, strict=True, extra="forbid", allow_inf_nan=False
    )

    batch: int
    gpu: str
    notes: int
    parts: int
    prompt_tokens: int
    output_tokens: int
    truncated_parts: int
    load_seconds: float
    translate_seconds: float
    memory_used_gb: float
    kv_cache_tokens: int | None
    kv_cache_max_concurrency: float | None
    max_num_seqs: int
    max_num_batched_tokens: int
    parts_per_note_p50: int
    parts_per_note_p95: int
    parts_per_note_max: int


def pilot_rows(workdirs: Sequence[PilotWorkdir]) -> tuple[TranslationPilotRow, ...]:
    """Ověří porovnatelnost a úplnost pilotu a sečte měření adresářů.

    Returns:
        Jeden veřejný řádek na adresář ve vstupním pořadí.

    Raises:
        InvalidInputError: Pilot je prázdný, neúplný nebo běhy nejsou porovnatelné.
    """
    if not workdirs or len({workdir.requests_sha256 for workdir in workdirs}) != 1:
        msg = "Pilot musí obsahovat adresáře se stejným otiskem požadavků."
        raise InvalidInputError(msg)
    if len({run.gpu for workdir in workdirs for run in workdir.runs}) > 1:
        msg = "Všechny běhy pilotu musí používat stejnou kartu GPU."
        raise InvalidInputError(msg)
    rows = []
    for workdir in workdirs:
        if not workdir.note_ids or not workdir.runs:
            msg = "Adresář pilotu musí obsahovat požadavky i běhy."
            raise InvalidInputError(msg)
        if any(run.requests_sha256 != workdir.requests_sha256 for run in workdir.runs):
            msg = "Otisk požadavků běhu neodpovídá adresáři pilotu."
            raise InvalidInputError(msg)
        if len({run.batch for run in workdir.runs}) != 1:
            msg = "Běhy jednoho adresáře musí mít stejnou velikost dávky."
            raise InvalidInputError(msg)
        starts = {run.started for run in workdir.runs}
        if any(batch.run not in starts for batch in workdir.batches):
            msg = "Dávka odkazuje na neznámý běh pilotu."
            raise InvalidInputError(msg)
        if sum(batch.requests for batch in workdir.batches) != len(workdir.note_ids):
            msg = "Počet požadavků dávek neodpovídá úplnému plánu pilotu."
            raise InvalidInputError(msg)
        parts_per_note = list(Counter(workdir.note_ids).values())
        last = max(workdir.runs, key=lambda run: run.started)
        rows.append(
            TranslationPilotRow(
                batch=last.batch,
                gpu=last.gpu,
                notes=len(parts_per_note),
                parts=len(workdir.note_ids),
                prompt_tokens=sum(batch.prompt_tokens for batch in workdir.batches),
                output_tokens=sum(batch.output_tokens for batch in workdir.batches),
                truncated_parts=sum(batch.truncated for batch in workdir.batches),
                load_seconds=sum(run.loaded_seconds for run in workdir.runs),
                translate_seconds=sum(batch.seconds for batch in workdir.batches),
                memory_used_gb=last.memory_used_gb,
                kv_cache_tokens=last.kv_cache_tokens,
                kv_cache_max_concurrency=last.kv_cache_max_concurrency,
                max_num_seqs=last.max_num_seqs,
                max_num_batched_tokens=last.max_num_batched_tokens,
                parts_per_note_p50=int(nearest_rank(parts_per_note, 50)),
                parts_per_note_p95=int(nearest_rank(parts_per_note, 95)),
                parts_per_note_max=max(parts_per_note),
            )
        )
    return tuple(rows)
