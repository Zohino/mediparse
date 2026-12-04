"""Proudové čtení zdroje a zápis korpusu překladu v parquetu."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

import pyarrow as pa
import pyarrow.parquet as pq
from records import SOURCE_LANG, TARGET_LANG, atomic_path

from mediparse.domain.digest import text_sha256
from mediparse.domain.inputs import InvalidInputError
from mediparse.infrastructure.note_table import SCHEMA
from mediparse.infrastructure.note_texts_parquet import ParquetNoteTexts
from mediparse.infrastructure.parquet_file import COMPRESSION, iter_batches

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterator, Mapping
    from pathlib import Path

BATCH_ROWS: Final = 1024
# Dávka drží texty v paměti; limit počtu řádků by u obřích zpráv překročil
# paměť sběru. Při zhruba 10 kB na zprávu tvoří skupinu stovky řádků.
BATCH_CHARS: Final = 4_000_000


@dataclass(frozen=True)
class SourceNote:
    """Text a přenášené sloupce jedné zdrojové zprávy."""

    note_id: str
    text: str
    row: Mapping[str, object]

    @property
    def sha256(self) -> str:
        """Otisk zdrojového textu v UTF-8."""
        return text_sha256(self.text)


def source_texts(path: Path) -> Iterator[SourceNote]:
    """Čte identifikátor a text v pořadí zdroje.

    Yields:
        Zprávy bez přenášených sloupců.
    """
    yield from _ordered(
        SourceNote(note_id, text, {})
        for batch in ParquetNoteTexts(path).batches()
        for note_id, text in batch
    )


def cohort_notes(path: Path) -> Iterator[SourceNote]:
    """Čte celé schéma anglické kohorty.

    Yields:
        Zprávy s pacientem a labely.

    Raises:
        InvalidInputError: Zdroj obsahuje jiný jazyk nebo není seřazený podle
            note_id bez opakování.
    """
    yield from _ordered(
        _english(row)
        for batch in iter_batches(path, SCHEMA, batch_size=BATCH_ROWS)
        for row in batch.to_pylist()
    )


def _english(row: dict[str, Any]) -> SourceNote:
    if row.pop("language") != SOURCE_LANG:
        msg = "Zdroj obsahuje řádek, který není v angličtině."
        raise InvalidInputError(msg)
    return SourceNote(row.pop("note_id"), row.pop("text"), row)


def _ordered(notes: Iterator[SourceNote]) -> Iterator[SourceNote]:
    previous: str | None = None
    for note in notes:
        # Neseřazený zdroj by slučování proudů tiše vynechalo.
        if previous is not None and note.note_id <= previous:
            msg = "Zdroj není seřazený podle note_id bez opakování."
            raise InvalidInputError(msg)
        previous = note.note_id
        yield note


@contextmanager
def cohort_writer(path: Path) -> Generator[Callable[[SourceNote, str], None]]:
    """Zapíše českou kohortu po dávkách a zveřejní ji atomicky.

    Yields:
        Zápis jedné zprávy s přenesenými sloupci zdroje.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with (
        atomic_path(path) as temporary,
        pq.ParquetWriter(temporary, SCHEMA, compression=COMPRESSION) as writer,
    ):
        rows: list[dict[str, object]] = []
        chars = 0

        def write(note: SourceNote, text: str) -> None:
            nonlocal chars
            rows.append({
                "note_id": note.note_id,
                **note.row,
                "language": TARGET_LANG,
                "text": text,
            })
            chars += len(text)
            if chars >= BATCH_CHARS:
                writer.write_table(pa.Table.from_pylist(rows, schema=SCHEMA))
                rows.clear()
                chars = 0

        try:
            yield write
        finally:
            # Zbytek se zapíše i po výjimce; neúplný dočasný soubor pak smaže atomic_path.
            if rows:
                writer.write_table(pa.Table.from_pylist(rows, schema=SCHEMA))
