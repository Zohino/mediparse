"""Parquet artefakty délek tokenů a částí překladu s pevným kontraktem Python → R."""

from __future__ import annotations

import json
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Final

import pyarrow as pa
import pyarrow.parquet as pq

from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.note_tokens import TOKEN_TABLES
from mediparse.infrastructure.eda_cache import cache_key
from mediparse.infrastructure.file_digest import file_sha256
from mediparse.infrastructure.hf_tokenizers import library_versions, tokenizer_specs
from mediparse.infrastructure.parquet_file import COMPRESSION
from mediparse.infrastructure.translation_script import load_translation

if TYPE_CHECKING:
    from collections.abc import Generator, Mapping, Sequence
    from pathlib import Path

    from mediparse.domain.note_tokens import (
        NoteTokens,
        ParallelTokens,
        SplitSample,
        TokenizerInfo,
        TranslationPart,
        TranslationPrompt,
    )
    from mediparse.domain.stage_tuning import EncoderSpec

TOKENIZERS_SCHEMA: Final = pa.schema([
    pa.field("tokenizer", pa.string(), nullable=False),
    pa.field("model", pa.string(), nullable=False),
    pa.field("revision", pa.string(), nullable=False),
    pa.field("window", pa.int32(), nullable=False),
    pa.field("model_length", pa.int32(), nullable=False),
    pa.field("role", pa.string(), nullable=False),
    pa.field("special_tokens", pa.int32(), nullable=False),
    pa.field("transformers", pa.string(), nullable=False),
])
PROMPT_SCHEMA: Final = pa.schema([
    pa.field("prompt_overhead", pa.int32(), nullable=False),
    pa.field("split_ratio", pa.float64(), nullable=False),
    pa.field("sample_limit", pa.int32(), nullable=False),
])
SAMPLE_SCHEMA: Final = pa.schema([
    pa.field("note_table", pa.string(), nullable=False),
    pa.field("note_id", pa.string(), nullable=False),
    pa.field("fits", pa.bool_(), nullable=False),
    pa.field("parts", pa.int32(), nullable=False),
    pa.field("unsplittable", pa.bool_(), nullable=False),
])
PARTS_SCHEMA: Final = pa.schema([
    pa.field("note_table", pa.string(), nullable=False),
    pa.field("note_id", pa.string(), nullable=False),
    pa.field("part", pa.int32(), nullable=False),
    pa.field("prompt_tokens", pa.int32(), nullable=False),
    pa.field("source_tokens", pa.int32(), nullable=False),
    pa.field("mid_section", pa.bool_(), nullable=False),
])
PARALLEL_SCHEMA: Final = pa.schema([
    pa.field("pair_id", pa.string(), nullable=False),
    pa.field("tokenizer", pa.string(), nullable=False),
    pa.field("english", pa.int32(), nullable=False),
    pa.field("czech", pa.int32(), nullable=False),
])


def note_tokens_schema(keys: Sequence[str]) -> pa.Schema:
    """Vrátí schéma délek podle pořadí tokenizérů.

    Returns:
        Identifikátor zprávy a celočíselné délky.
    """
    return pa.schema([
        pa.field("note_id", pa.string(), nullable=False),
        *(pa.field(key, pa.int32(), nullable=False) for key in keys),
    ])


def artifacts(keys: Sequence[str]) -> tuple[tuple[str, pa.Schema], ...]:
    """Vrátí jména artefaktů a jejich schémata.

    Returns:
        Kontrakty všech tabulek skupiny tokens.
    """
    return (
        *(
            (f"note_tokens_{table}.parquet", note_tokens_schema(keys))
            for table in TOKEN_TABLES
        ),
        ("tokenizers.parquet", TOKENIZERS_SCHEMA),
        ("translation_prompt.parquet", PROMPT_SCHEMA),
        ("translation_sample.parquet", SAMPLE_SCHEMA),
        ("translation_parts.parquet", PARTS_SCHEMA),
        ("parallel_tokens.parquet", PARALLEL_SCHEMA),
    )


ARTIFACT_NAMES: Final = tuple(name for name, _ in artifacts(()))


@dataclass(frozen=True)
class _TokenWriter:
    writers: Mapping[str, pq.ParquetWriter]

    def notes(self, table: str, rows: Sequence[NoteTokens]) -> None:
        """Zapíše délky zpráv jedné tabulky."""
        writer = self.writers[f"note_tokens_{table}.parquet"]
        writer.write_table(
            pa.Table.from_pylist(
                [{"note_id": row.note_id, **row.lengths} for row in rows],
                schema=writer.schema,
            )
        )

    def sample(self, rows: Sequence[SplitSample]) -> None:
        """Zapíše přesné dělení vzorku."""
        self._write("translation_sample.parquet", rows)

    def parts(self, rows: Sequence[TranslationPart]) -> None:
        """Zapíše rozpočet a hranice sekcí částí."""
        self._write("translation_parts.parquet", rows)

    def parallel(self, rows: Sequence[ParallelTokens]) -> None:
        """Zapíše délky paralelních syntetických textů."""
        self._write("parallel_tokens.parquet", rows)

    def settings(
        self, infos: Sequence[TokenizerInfo], prompt: TranslationPrompt
    ) -> None:
        """Zapíše parametry tokenizérů a překladu."""
        self._write("tokenizers.parquet", infos)
        self._write("translation_prompt.parquet", [prompt])

    def _write(
        self,
        name: str,
        rows: Sequence[
            NoteTokens
            | SplitSample
            | ParallelTokens
            | TokenizerInfo
            | TranslationPrompt
            | TranslationPart
        ],
    ) -> None:
        writer = self.writers[name]
        writer.write_table(
            pa.Table.from_pylist([asdict(row) for row in rows], schema=writer.schema)
        )


@dataclass(frozen=True)
class ParquetNoteTokens:
    """Vlastník zapisovačů všech artefaktů skupiny tokenů."""

    directory: Path
    keys: Sequence[str]

    @contextmanager
    def writer(self) -> Generator[_TokenWriter]:
        """Otevře i prázdné soubory s pevným schématem a po výpočtu je zavře.

        Yields:
            Sink tokenových faktů.

        Raises:
            InvalidInputError: Artefakty nelze zapsat.
        """
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            with ExitStack() as stack:
                writers = {
                    name: stack.enter_context(
                        pq.ParquetWriter(
                            self.directory / name, schema, compression=COMPRESSION
                        )
                    )
                    for name, schema in artifacts(self.keys)
                }
                yield _TokenWriter(writers)
        except (OSError, pa.ArrowException) as error:
            msg = f"Délky tokenů nelze zapsat: {type(error).__name__}."
            raise InvalidInputError(msg) from None


def tokens_key(
    views: Mapping[str, Path],
    sources: Mapping[str, Path],
    encoders: Sequence[EncoderSpec],
) -> str:
    """Otiskne tabulky, skripty, páry, lexikon, revize a verze tokenizace.

    Returns:
        Klíč skupiny tokens se stejnou konstrukcí jako cache sešitu 9.

    Raises:
        InvalidInputError: Vstup klíče nelze přečíst.
    """
    script = load_translation(sources["translation"])
    translation_model = (script.model, script.revision, script.window)
    try:
        inputs = [(name, file_sha256(views[name]).encode()) for name in TOKEN_TABLES]
        inputs.extend(_source_bytes(sources))
        inputs.append((
            "tokenizers",
            json.dumps(
                tokenizer_specs(encoders, *translation_model), sort_keys=True
            ).encode(),
        ))
        inputs.extend(library_versions())
        return cache_key(inputs)
    except OSError as error:
        msg = f"Vstup klíče cache nelze přečíst: {type(error).__name__}."
        raise InvalidInputError(msg) from None


def _source_bytes(sources: Mapping[str, Path]) -> Generator[tuple[str, bytes]]:
    """Pojmenuje bajty souborů a přímých souborů vstupních adresářů.

    Yields:
        Klíč vstupu nebo klíč se jménem souboru a jeho bajty.
    """
    for name, source in sources.items():
        if source.is_file():
            yield name, source.read_bytes()
            continue
        for path in sorted(source.iterdir()):
            if path.is_file():
                yield f"{name}/{path.name}", path.read_bytes()
