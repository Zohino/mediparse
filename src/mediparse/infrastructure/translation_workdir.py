"""Formát pracovního adresáře překladu: plán JSON Lines, výstupy, běhy a dávky i v souborech shardů."""

from __future__ import annotations

from contextlib import ExitStack
from datetime import datetime
from itertools import chain, groupby
from typing import TYPE_CHECKING, Final

from pydantic import BaseModel, ConfigDict, PositiveInt

from mediparse.domain.digest import CommitSha, Sha256, listing_sha256
from mediparse.domain.inputs import InvalidInputError

# Pydantic vyhodnocuje typ zděděného pole při sestavení modelu za běhu.
from mediparse.domain.translation_plan import Decoding, Filling, Masking
from mediparse.domain.translation_run import TranslationBatch, TranslationRunLine
from mediparse.infrastructure.file_digest import file_sha256
from mediparse.infrastructure.input_file import input_errors, parse_file
from mediparse.infrastructure.json_file import json_lines, parse_lines

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator
    from io import TextIOWrapper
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
    root: Path, request: type[R]
) -> tuple[PlanHeader, Iterator[R]]:
    """Načte hlavičku plánu a vrátí požadavky jako proud po řádcích.

    Returns:
        Hlavička a požadavky v pořadí plánu.

    Raises:
        InvalidInputError: Soubor chybí, je prázdný nebo neodpovídá schématu.
    """
    path = root / REQUESTS_NAME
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


def note_parts[R: TranslationRequest](
    root: Path, requests: Iterable[R]
) -> Iterator[tuple[tuple[R, ...], tuple[TranslationOutput, ...]]]:
    """Páruje souvislé skupiny plánu s posledním výstupem každého klíče.

    Yields:
        Požadavky a výstupy jedné zprávy v pořadí plánu.

    Raises:
        InvalidInputError: Chybí výstup, skupina se opakuje nebo se liší otisky.
    """
    # Texty kohorty zabírají GB, proto index uchovává jen soubor a pozici.
    index: dict[str, tuple[Path, int]] = {}
    with ExitStack() as stack:
        streams = {}
        for path in record_files(root, OUTPUTS_NAME):
            with input_errors(path):
                stream = stack.enter_context(path.open(encoding="utf-8"))
                streams[path] = stream
                index.update(
                    (key, (path, offset)) for key, offset in _output_positions(stream)
                )
        seen: set[str] = set()
        for note_id, group in groupby(requests, key=lambda request: request.note_id):
            parts = tuple(group)
            if note_id in seen:
                msg = "Zpráva je rozdělena do více skupin plánu."
                raise InvalidInputError(msg)
            seen.add(note_id)
            if len({part.source_sha256 for part in parts}) != 1:
                msg = "Požadavky zprávy nemají stejný otisk zdroje."
                raise InvalidInputError(msg)
            yield (
                parts,
                tuple(_indexed_output(part.key, index, streams) for part in parts),
            )


def _output_positions(stream: TextIOWrapper) -> Iterator[tuple[str, int]]:
    while True:
        offset = stream.tell()
        line = stream.readline()
        if not line:
            return
        if line.strip():
            yield TranslationOutput.model_validate_json(line).key, offset


def _indexed_output(
    key: str, index: dict[str, tuple[Path, int]], streams: dict[Path, TextIOWrapper]
) -> TranslationOutput:
    if key not in index:
        msg = "Chybí výstup překladu pro požadavek."
        raise InvalidInputError(msg)
    path, offset = index[key]
    with input_errors(path):
        streams[path].seek(offset)
        return TranslationOutput.model_validate_json(streams[path].readline())


def requests_sha256(root: Path) -> str:
    """Vrátí SHA-256 souboru plánu.

    Returns:
        Otisk všech bajtů plánu.
    """
    return file_sha256(root / REQUESTS_NAME)


_LENIENT: Final = ConfigDict(
    frozen=True,
    strict=True,
    extra="ignore",
    allow_inf_nan=False,
    hide_input_in_errors=True,
)


class _RunLine(TranslationRunLine):
    # Producent navíc zapisuje celkovou paměť GPU, kterou pilot nepublikuje.
    model_config = _LENIENT

    # Běhy pilotů S51 a S61a pole nemají a všechny plnily pevně.
    filling: Filling = "fixed"


def read_runs(root: Path) -> tuple[TranslationRunLine, ...]:
    """Načte běhy včetně starších záznamů s pevným plněním.

    Returns:
        Běhy ze základu i shardů.
    """
    return tuple(
        TranslationRunLine(**line.model_dump())
        for line in read_records(root, RUNS_NAME, _RunLine)
    )


def read_batches(root: Path) -> tuple[TranslationBatch, ...]:
    """Načte měření všech dávek.

    Returns:
        Dávky ze základu i shardů.
    """
    return read_records(root, BATCHES_NAME, TranslationBatch)
