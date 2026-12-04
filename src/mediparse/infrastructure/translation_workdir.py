"""Formát pracovního adresáře překladu: plán JSON Lines, výstupy, běhy a dávky i v souborech shardů."""

from __future__ import annotations

from datetime import datetime
from itertools import chain
from typing import TYPE_CHECKING, Final

from pydantic import BaseModel, ConfigDict, PositiveInt

from mediparse.domain.digest import CommitSha, Sha256, listing_sha256
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.translation_plan import Decoding, Masking
from mediparse.infrastructure.file_digest import file_sha256
from mediparse.infrastructure.input_file import input_errors, parse_file
from mediparse.infrastructure.json_file import json_lines, parse_lines

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from pathlib import Path

REQUESTS_NAME: Final = "requests.jsonl"
RUNS_NAME: Final = "runs.jsonl"
OUTPUTS_NAME: Final = "outputs.jsonl"
BATCHES_NAME: Final = "batches.jsonl"


def record_files(root: Path, name: str) -> list[Path]:
    """Najde základní soubor a pak shardy v lexikografickém pořadí.

    Returns:
        Soubory ve stejném pořadí jako u producenta.

    Raises:
        InvalidInputError: Neexistuje základní soubor ani shard.
    """
    base = root / name
    files = ([base] if base.exists() else []) + sorted(
        root.glob(f"{base.stem}.*-of-*{base.suffix}")
    )
    if not files:
        msg = f"Soubor {base} ani jeho shardy neexistují."
        raise InvalidInputError(msg)
    return files


def read_records[M: BaseModel](root: Path, name: str, model: type[M]) -> tuple[M, ...]:
    """Načte záznamy ze základu i všech shardů.

    Returns:
        Záznamy v pořadí souborů a jejich řádků.

    Raises:
        InvalidInputError: Soubor ani shard neexistuje, nelze ho přečíst
            nebo neodpovídá schématu.
    """
    return tuple(
        chain.from_iterable(
            parse_file(path, parse_lines(model)) for path in record_files(root, name)
        )
    )


def outputs_sha256(root: Path) -> str:
    """Spočítá otisk seznamu všech souborů výstupů.

    Returns:
        SHA-256 seznamu jmen a otisků souborů.

    Raises:
        InvalidInputError: Soubor ani shard neexistuje nebo ho nelze přečíst.
    """
    return listing_sha256(
        (path.name, file_sha256(path)) for path in record_files(root, OUTPUTS_NAME)
    )


class PlanHeader(BaseModel):
    """Společná hlavička plánu překladu JSON Lines."""

    model_config = ConfigDict(
        frozen=True, strict=True, extra="ignore", hide_input_in_errors=True
    )

    model: str
    revision: CommitSha
    dtype: str
    window: PositiveInt
    max_model_len: PositiveInt
    decoding: Decoding
    masking: Masking


def read_plan[R: BaseModel](
    path: Path, request: type[R]
) -> tuple[PlanHeader, Iterator[R]]:
    """Načte hlavičku plánu a vrátí požadavky jako proud po řádcích.

    Returns:
        Hlavička a požadavky v pořadí plánu.

    Raises:
        InvalidInputError: Soubor chybí, je prázdný nebo neodpovídá schématu.
    """
    with input_errors(path), path.open(encoding="utf-8") as stream:
        header = PlanHeader.model_validate_json(stream.readline())

    def requests() -> Iterator[R]:
        with input_errors(path), path.open(encoding="utf-8") as stream:
            next(stream, None)
            yield from json_lines(stream, request)

    return header, requests()


class TranslationRequest(BaseModel):
    """Požadovaná část zprávy s otiskem původního zdroje."""

    model_config = ConfigDict(
        frozen=True, strict=True, extra="ignore", hide_input_in_errors=True
    )

    note_id: str
    key: str
    source_sha256: Sha256


class TranslationOutput(BaseModel):
    """Výstup části bez úniku vstupního textu při chybě schématu."""

    model_config = ConfigDict(
        frozen=True, strict=True, extra="ignore", hide_input_in_errors=True
    )

    key: str
    run: datetime
    text: str
    finish_reason: str | None = None


def note_outputs(
    root: Path, requests: Sequence[TranslationRequest]
) -> dict[str, tuple[TranslationOutput, ...]]:
    """Načte poslední výstup pro klíč a seskupí části v pořadí plánu.

    Returns:
        Zprávy v pořadí prvního požadavku, části v pořadí plánu.

    Raises:
        InvalidInputError: Soubor je neplatný nebo požadavku chybí výstup.
    """
    outputs = {
        output.key: output
        for output in read_records(root, OUTPUTS_NAME, TranslationOutput)
    }
    grouped: dict[str, list[TranslationOutput]] = {}
    for request in requests:
        if request.key not in outputs:
            msg = "Chybí výstup překladu pro požadavek."
            raise InvalidInputError(msg)
        grouped.setdefault(request.note_id, []).append(outputs[request.key])
    return {note_id: tuple(parts) for note_id, parts in grouped.items()}


def note_sources(requests: Sequence[TranslationRequest]) -> dict[str, str]:
    """Seskupí zdroje zpráv a odmítne různé otisky částí téže zprávy.

    Returns:
        Otisk zdroje pro každou zprávu.

    Raises:
        InvalidInputError: Části jedné zprávy nemají stejný otisk zdroje.
    """
    sources: dict[str, str] = {}
    for request in requests:
        if (
            request.note_id in sources
            and sources[request.note_id] != request.source_sha256
        ):
            msg = "Požadavky zprávy nemají stejný otisk zdroje."
            raise InvalidInputError(msg)
        sources[request.note_id] = request.source_sha256
    return sources
