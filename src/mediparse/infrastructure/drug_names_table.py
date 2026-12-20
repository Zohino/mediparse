"""Strážené názvy předpisů a soukromý parquet převodu na látky."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import pyarrow as pa

from mediparse.infrastructure.duckdb_parquet import duckdb_errors
from mediparse.infrastructure.parquet_file import write_rows

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from mediparse.domain.extraction_entity import Entity
    from mediparse.infrastructure.eda_duckdb import EdaDatabase

DRUG_NAMES_FILE = "drug_names.parquet"
SCHEMA = pa.schema([
    pa.field(name, pa.string(), nullable=False) for name in ("name", "entity")
])


@dataclass(frozen=True)
class PrescriptionDrugNames:
    """Názvy z tabulky prescriptions dostupné přes stráž EDA."""

    database: EdaDatabase

    def drug_names(self) -> list[str | None]:
        """Přečte odlišné surové názvy.

        Returns:
            Názvy včetně NULL.
        """
        with (
            duckdb_errors("Tabulku prescriptions nelze číst"),
            self.database.connect() as con,
        ):
            return [
                row[0]
                for row in con.execute(
                    "SELECT DISTINCT drug FROM prescriptions"
                ).fetchall()
            ]


@dataclass(frozen=True)
class ParquetDrugNames:
    """Zapisovač kontraktu název předpisu → účinná látka."""

    path: Path

    def write(self, entities: Mapping[str, Entity]) -> None:
        """Zapíše přiřazené názvy seřazené podle surového názvu."""
        write_rows(
            self.path,
            ({"name": name, "entity": entities[name].key} for name in sorted(entities)),
            SCHEMA,
        )
