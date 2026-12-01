"""Převod CSV tabulky MIMIC na parquet po blocích: paměť drží jen jeden blok, i když tabulka má gigabajty."""

from __future__ import annotations

import csv
import gzip
import io
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, override

import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.mimic_table import TableShape
from mediparse.infrastructure.file_digest import file_sha256
from mediparse.infrastructure.parquet_file import COMPRESSION

if TYPE_CHECKING:
    from collections.abc import Buffer
    from pathlib import Path

BLOCK_SIZE: Final = 64 * 1024 * 1024


def _open_binary(source: Path) -> gzip.GzipFile | io.BufferedReader:
    # Komprimovanost určuje přípona, ne obsah: gzip, který nejde rozbalit, musí selhat,
    # ne projít jako prosté CSV.
    if source.suffix == ".gz":
        return gzip.open(source, "rb")
    return source.open("rb")


def _header(source: Path) -> tuple[str, ...]:
    with io.TextIOWrapper(
        _open_binary(source), encoding="utf-8-sig", newline=""
    ) as stream:
        return tuple(next(csv.reader(stream), ()))


# pyarrow přijme neuzavřenou uvozovku na konci souboru mlčky. Uvozovka uvnitř pole se
# v CSV zdvojuje (""), takže lichý počet bytů " v celém souboru znamená neuzavřené pole.
# Počítá se ve stejném průchodu jako převod, protože druhý průchod by znovu přečetl
# celý soubor (discharge má 1,1 GB gz).
class _QuoteCounter(io.RawIOBase):
    def __init__(self, inner: io.BufferedIOBase) -> None:
        super().__init__()
        self._inner = inner
        self.quotes = 0

    @override
    def readable(self) -> bool:
        return not self.closed

    @override
    def readinto(self, buffer: Buffer) -> int:
        count = self._inner.readinto(buffer) or 0
        self.quotes += bytes(memoryview(buffer)[:count]).count(b'"')
        return count


@dataclass(frozen=True)
class CsvParquetConversion:
    """Bezeztrátová kopie ``.csv.gz`` nebo ``.csv`` do jednoho souboru parquet: všechny sloupce string, prázdná hodnota NULL."""

    source: Path
    parquet: Path
    block_size: int = BLOCK_SIZE

    @property
    def target(self) -> str:
        """Vrátí cestu výsledku pro log.

        Returns:
            Textová cesta parquetu.
        """
        return str(self.parquet)

    def convert(self) -> TableShape:
        """Přečte CSV po blocích a každý blok zapíše jako skupinu řádků.

        Returns:
            Počet zapsaných záznamů a sloupce zapsaného parquetu.

        Raises:
            InvalidInputError: Soubor chybí, nejde rozbalit nebo není platné CSV.
        """
        try:
            columns = _header(self.source)
            return self._write(columns)
        except FileNotFoundError as error:
            msg = f"Soubor {self.source} neexistuje."
            raise InvalidInputError(msg) from error
        except (OSError, EOFError, UnicodeDecodeError, pa.ArrowException) as error:
            msg = f"Soubor {self.source} nejde převést na parquet: {type(error).__name__}."
            # Text výjimky nese hodnoty buněk z MIMIC; nesmí do hlášky ani do logu, a proto
            # jen její typ a ``from None``.
            raise InvalidInputError(msg) from None

    def _write(self, columns: tuple[str, ...]) -> TableShape:
        with _open_binary(self.source) as stream:
            counter = _QuoteCounter(stream)
            shape = self._write_blocks(counter, columns)
        if counter.quotes % 2:
            msg = f"Soubor {self.source} má neuzavřené pole v uvozovkách."
            raise InvalidInputError(msg)
        return shape

    def _write_blocks(
        self, stream: io.RawIOBase, columns: tuple[str, ...]
    ) -> TableShape:
        reader = pacsv.open_csv(
            stream,
            read_options=pacsv.ReadOptions(block_size=self.block_size),
            parse_options=pacsv.ParseOptions(newlines_in_values=True),
            convert_options=pacsv.ConvertOptions(
                column_types=dict.fromkeys(columns, pa.string()),
                strings_can_be_null=True,
                # Výchozí seznam PyArrow by zničil i doslovné řetězce NA, NULL či nan.
                null_values=[""],
            ),
        )
        records = 0
        self.parquet.parent.mkdir(parents=True, exist_ok=True)
        with pq.ParquetWriter(
            self.parquet, reader.schema, compression=COMPRESSION
        ) as writer:
            for batch in reader:
                writer.write_batch(batch)
                records += batch.num_rows
        return TableShape(records=records, columns=tuple(reader.schema.names))


@dataclass(frozen=True)
class CsvTable:
    """CSV soubor s názvem pro diagnostiku a aktuálním otiskem."""

    path: Path

    @property
    def source(self) -> str:
        """Vrátí název souboru bez adresáře.

        Returns:
            Název CSV.
        """
        return self.path.name

    def sha256(self) -> str:
        """Spočte aktuální otisk CSV.

        Returns:
            SHA-256 souboru.
        """
        return file_sha256(self.path)
