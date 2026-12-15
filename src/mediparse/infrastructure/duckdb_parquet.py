"""Společné části spojení DuckDB nad parquetem: pohled a umístění spillu."""

from __future__ import annotations

from contextlib import contextmanager, suppress
from typing import TYPE_CHECKING, Final

import duckdb

from mediparse.domain.inputs import InvalidInputError

if TYPE_CHECKING:
    from collections.abc import Generator, Mapping
    from pathlib import Path

# Spill leží vedle dat pod resources/mimic, kam míří deny pravidla pro dočasná data.
SPILL_DIRECTORY: Final = "duckdb-tmp"
# PyArrow při přetypování na schéma (NULL, jiná jména či pořadí sloupců)
# hází holý ValueError, který ArrowInvalid nezachytí.
_TABLE_ERRORS: Final = (duckdb.Error, OSError, ValueError)


def create_parquet_view(con: duckdb.DuckDBPyConnection, name: str, path: Path) -> None:
    """Založí pohled ``name`` nad souborem parquet.

    Args:
        con: Spojení DuckDB.
        name: Jméno pohledu.
        path: Soubor parquet.

    Raises:
        InvalidInputError: Soubor nejde číst.
    """
    try:
        con.read_parquet(str(path)).create_view(name)
    except duckdb.Error as error:
        msg = f"Tabulka {path} nejde číst: {type(error).__name__}."
        # Text výjimky nese hodnoty buněk z MIMIC; nesmí do hlášky ani do logu, a proto
        # jen její typ a ``from None``.
        raise InvalidInputError(msg) from None


def connect_views(spill: Path, views: Mapping[str, Path]) -> duckdb.DuckDBPyConnection:
    """Připojí pohledy nad parquetem a umístí spill do předané cesty.

    Returns:
        Spojení, které zavírá volající.

    Raises:
        InvalidInputError: Vstupní tabulka nejde číst.
    """
    spill.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(config={"temp_directory": str(spill)})
    try:
        for name, path in views.items():
            create_parquet_view(con, name, path)
    except InvalidInputError:
        con.close()
        raise
    return con


@contextmanager
def duckdb_errors(
    message: str,
    *,
    output: Path | None = None,
) -> Generator[None]:
    """Přeloží technické chyby bez hodnot buněk a uklidí neúspěšný výstup.

    Yields:
        Operace nad tabulkami, nikoli tělo use casu.

    Raises:
        InvalidInputError: Čtení nebo zápis selhal.
    """
    try:
        yield
    except _TABLE_ERRORS as error:
        if output is None and isinstance(error, InvalidInputError):
            raise
        if output is not None:
            # Rodič výstupu může být soubor; úklid nesmí zakrýt původní chybu.
            with suppress(OSError):
                output.unlink(missing_ok=True)
        # Text chyby může obsahovat hodnoty buněk, proto ven smí jen její typ.
        msg = f"{message}: {type(error).__name__}."
        raise InvalidInputError(msg) from None
