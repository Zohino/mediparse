"""Čtení a zápis identifikátorů a textů zpráv v parquetu."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Final

import pyarrow as pa
import pyarrow.parquet as pq

from mediparse.domain.digest import text_sha256
from mediparse.domain.inputs import InvalidInputError
from mediparse.infrastructure.parquet_file import write_table

if TYPE_CHECKING:
    from collections.abc import Generator, Iterable
    from pathlib import Path


SCHEMA: Final = pa.schema([
    pa.field("note_id", pa.string(), nullable=False),
    pa.field("text", pa.string(), nullable=False),
])


@dataclass(frozen=True)
class ParquetNoteTexts:
    """Texty zpráv z parquetu v omezených dávkách."""

    path: Path

    def batches(self) -> Generator[list[tuple[str, str]]]:
        """Čte jen identifikátory a text, bez řazení celé tabulky.

        Yields:
            Dávky v pořadí souboru.

        Raises:
            InvalidInputError: Tabulka nejde číst nebo obsahuje neřetězcové hodnoty.
        """
        try:
            with pq.ParquetFile(self.path) as source:
                for batch in source.iter_batches(batch_size=2000, columns=SCHEMA.names):
                    yield _text_pairs(batch, self.path.stem)
        except (OSError, pa.ArrowException, KeyError) as error:
            msg = f"Tabulku {self.path.stem} nelze číst: {type(error).__name__}."
            raise InvalidInputError(msg) from None


def _text_pairs(batch: pa.RecordBatch, table: str) -> list[tuple[str, str]]:
    rows = batch.to_pydict()
    pairs = list(zip(rows["note_id"], rows["text"], strict=True))
    if any(not isinstance(value, str) for pair in pairs for value in pair):
        msg = f"Tabulka {table} musí obsahovat note_id a text bez NULL jako řetězce."
        raise InvalidInputError(msg)
    return pairs


@dataclass(frozen=True)
class NoteTextTable:
    """Tabulka textů vzorku s jednou načteným indexem zdroje."""

    path: Path

    @cached_property
    def _texts(self) -> dict[str, str]:
        return dict(
            pair for batch in ParquetNoteTexts(self.path).batches() for pair in batch
        )

    def read(self, note_id: str, sha256: str) -> str:
        """Přečte neprázdný zdroj a ověří otisk textu v UTF-8.

        Returns:
            Text zdrojové zprávy.

        Raises:
            InvalidInputError: Zdroj nelze přečíst, je prázdný nebo má jiný otisk.
        """
        try:
            text = self._texts[note_id]
        except (InvalidInputError, KeyError):
            msg = "Zdrojovou zprávu nelze přečíst."
            raise InvalidInputError(msg) from None
        if text_sha256(text) != sha256 or not text.strip():
            msg = "Zdrojová zpráva je prázdná nebo má jiný otisk."
            raise InvalidInputError(msg)
        return text

    def has_texts(self) -> bool:
        """Zjistí přítomnost výstupní tabulky.

        Returns:
            Zda soubor existuje.
        """
        return self.path.exists()

    def write(self, notes: Iterable[tuple[str, str]]) -> int:
        """Zapíše vzorek seřazený podle identifikátorů.

        Returns:
            Počet zapsaných zpráv.
        """
        rows = sorted(notes)
        write_table(
            self.path,
            {
                "note_id": [note_id for note_id, _ in rows],
                "text": [text for _, text in rows],
            },
            SCHEMA,
        )
        return len(rows)
