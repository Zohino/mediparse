"""Hranice souborů parquet: čtení se schématem, zápis s jednotnou kompresí a převod hodnot sloupců na doménové typy; chyby překládá na InvalidInputError."""

from __future__ import annotations

from contextlib import contextmanager
from itertools import batched
from typing import TYPE_CHECKING, Final

import pyarrow as pa
import pyarrow.parquet as pq

from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.inputs import InvalidInputError

if TYPE_CHECKING:
    from collections.abc import Generator, Iterable, Iterator, Mapping, Sequence
    from pathlib import Path

    from mediparse.domain.note import NoteIdentityError

COMPRESSION: Final = "zstd"
ROWS_PER_BATCH: Final = 2000


def read_table(path: Path, schema: pa.Schema) -> pa.Table:
    """Přečte celý soubor parquet a ověří, že má přesně dané schéma.

    Returns:
        Tabulka se schématem `schema`.

    Raises:
        InvalidInputError: Soubor neexistuje, není parquet nebo má jiné schéma.
    """
    with _parquet_errors(path):
        table = pq.read_table(path)
        _ensure_schema(path, table.schema, schema)
    return table


def iter_batches(
    path: Path, schema: pa.Schema, *, columns: list[str] | None = None, batch_size: int
) -> Iterator[pa.RecordBatch]:
    """Proudově přečte dávky a před projekcí sloupců ověří celé schéma souboru.

    Yields:
        Dávky v pořadí souboru, případně omezené na požadované sloupce.

    Raises:
        InvalidInputError: Soubor neexistuje, není parquet nebo má jiné schéma.
    """
    with open_parquet(path, schema) as source:
        yield from source.iter_batches(batch_size=batch_size, columns=columns)


@contextmanager
def open_parquet(path: Path, schema: pa.Schema) -> Generator[pq.ParquetFile]:
    """Otevře parquet s ověřeným schématem a překladem chyb.

    Yields:
        Soubor pro čtení metadat a vybraných skupin řádků.
    """
    with _parquet_errors(path), pq.ParquetFile(path) as source:
        _ensure_schema(path, source.schema_arrow, schema)
        yield source


def write_batches(
    path: Path, batches: Iterable[pa.RecordBatch], schema: pa.Schema
) -> None:
    """Zapíše proud dávek s jednotnou kompresí včetně prázdné tabulky."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with pq.ParquetWriter(path, schema, compression=COMPRESSION) as writer:
        # Chyby zdroje dávek překládá jeho adaptér, aby nevypsal hodnoty buněk.
        for batch in batches:
            with _parquet_errors(path):
                writer.write_batch(batch)


def write_row_batches(
    path: Path,
    rows: Iterable[Mapping[str, object]],
    schema: pa.Schema,
    *,
    subject: str,
    batch_size: int = ROWS_PER_BATCH,
) -> None:
    """Zapíše proud řádků po dávkách a skryje hodnoty při chybě zápisu.

    Na rozdíl od `write_rows` nedrží celou tabulku v paměti.

    Raises:
        InvalidInputError: Výstup nelze zapsat nebo zdroj řádků odmítl běžet.
    """
    batches = (
        pa.RecordBatch.from_pylist(batch, schema=schema)
        for batch in batched(rows, batch_size, strict=False)
    )
    with write_errors(subject):
        write_batches(path, batches, schema)


@contextmanager
def write_errors(subject: str) -> Generator[None]:
    """Přeloží chyby zápisu bez hodnot buněk a zachová doménové vysvětlení.

    Yields:
        Kontext zápisu a souvisejícího výpočtu.

    Raises:
        InvalidInputError: Zápis nebo související výpočet selhal.
    """
    try:
        yield
    # Doménová chyba dědí z ValueError; vysvětlení zdroje řádků musí zůstat.
    except InvalidInputError:
        raise
    except (OSError, ValueError, pa.ArrowException) as error:
        # Text chyby může nést hodnoty buněk, proto ven smí jen její typ.
        msg = f"{subject} nelze zapsat: {type(error).__name__}."
        raise InvalidInputError(msg) from None


@contextmanager
def _parquet_errors(path: Path) -> Generator[None]:
    try:
        yield
    except FileNotFoundError as error:
        msg = f"Soubor {path} neexistuje."
        raise InvalidInputError(msg) from error
    except InvalidInputError:
        raise
    except ValueError as error:
        msg = f"Soubor {path} neodpovídá schématu: {error}"
        raise InvalidInputError(msg) from error


def _ensure_schema(path: Path, actual: pa.Schema, expected: pa.Schema) -> None:
    if not actual.equals(expected):
        msg = f"Soubor {path} neodpovídá schématu: čekané sloupce {', '.join(expected.names)}."
        raise InvalidInputError(msg)


def write_table(
    path: Path, columns: Mapping[str, Sequence[object]], schema: pa.Schema
) -> None:
    """Zapíše sloupce se schématem do souboru parquet a vytvoří chybějící adresáře.

    Args:
        path: Cíl zápisu.
        columns: Hodnoty sloupců podle jména.
        schema: Schéma souboru, podle kterého se hodnoty převedou.

    Raises:
        InvalidInputError: Výstup nelze zapsat.
    """
    with write_errors(f"Soubor {path}"):
        write_arrow(path, pa.Table.from_pydict(dict(columns), schema=schema))


def write_rows(
    path: Path, rows: Iterable[Mapping[str, object]], schema: pa.Schema
) -> None:
    """Zapíše řádky se schématem do souboru parquet a vytvoří chybějící adresáře.

    Args:
        path: Cíl zápisu.
        rows: Řádky jako slovníky sloupec na hodnotu.
        schema: Schéma souboru, podle kterého se hodnoty převedou.

    Raises:
        InvalidInputError: Výstup nelze zapsat nebo zdroj řádků odmítl běžet.
    """
    with write_errors(f"Soubor {path}"):
        write_arrow(path, pa.Table.from_pylist(list(rows), schema=schema))


def write_arrow(path: Path, table: pa.Table) -> None:
    """Zapíše tabulku s jednotnou kompresí a založí nadřazený adresář."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path, compression=COMPRESSION)


def concat_files(target: Path, sources: Sequence[Path], schema: pa.Schema) -> None:
    """Složí díly se stejným schématem do jediné tabulky v pořadí vstupů."""
    write_arrow(
        target, pa.concat_tables([read_table(source, schema) for source in sources])
    )


def parse_diagnosis(path: Path, value: str) -> Diagnosis:
    """Převede text ze sloupce souboru na diagnózu.

    Returns:
        Diagnóza téhož jména.

    Raises:
        InvalidInputError: Hodnota není diagnóza.
    """
    try:
        return Diagnosis(value)
    except ValueError:
        msg = f"Soubor {path} obsahuje neznámou diagnózu ve sloupci diagnosis."
        raise InvalidInputError(msg) from None


def note_identity_error(path: Path, error: NoteIdentityError) -> InvalidInputError:
    """Chyba identity zprávy řádku souboru jako chyba vstupu bez identifikátorů.

    Returns:
        Chyba s cestou a typem původní výjimky; volající ji vyhodí ``from None``.
    """
    # Text výjimky nese note_id, tedy subject_id pacienta MIMIC; nesmí do hlášky
    # ani do logu, a proto jen její typ.
    msg = (
        f"Soubor {path} obsahuje zprávu, jejíž note_id nepatří "
        f"jejímu subject_id: {type(error).__name__}."
    )
    return InvalidInputError(msg)


def write_string_table(
    path: Path, columns: Sequence[str], rows: Sequence[Mapping[str, str | None]]
) -> None:
    """Zapíše soubor parquet se samými řetězcovými sloupci a vytvoří chybějící adresáře.

    Args:
        path: Cíl zápisu.
        columns: Sloupce v pořadí souboru.
        rows: Řádky jako slovníky sloupec na hodnotu.
    """
    write_rows(path, rows, _string_schema(columns))


def read_string_table(path: Path, columns: Sequence[str]) -> list[dict[str, str]]:
    """Přečte řetězcové sloupce v přesném pořadí.

    Returns:
        Řádky tabulky jako slovníky.

    Raises:
        InvalidInputError: Soubor chybí, není parquet, má jiné schéma nebo NULL.
    """
    table = read_table(path, _string_schema(columns))
    return _non_null_string_rows(path, table)


def read_string_columns(path: Path, columns: Sequence[str]) -> list[dict[str, str]]:
    """Přečte vybrané řetězcové sloupce a ostatní ignoruje.

    Returns:
        Řádky vybraných sloupců bez NULL.

    Raises:
        InvalidInputError: Soubor nebo sloupce chybí, mají jiný typ nebo NULL.
    """
    with _parquet_errors(path):
        table = pq.read_table(path, columns=list(columns))
        _ensure_schema(path, table.schema, _string_schema(columns))
    return _non_null_string_rows(path, table)


def _non_null_string_rows(path: Path, table: pa.Table) -> list[dict[str, str]]:
    if any(column.null_count for column in table.itercolumns()):
        msg = f"Soubor {path} obsahuje prázdnou hodnotu."
        raise InvalidInputError(msg)
    return table.to_pylist()


def _string_schema(columns: Sequence[str]) -> pa.Schema:
    return pa.schema([pa.field(column, pa.string()) for column in columns])
