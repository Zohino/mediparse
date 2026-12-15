"""Spojení reference s kohortou v DuckDB a proudový zápis parquetu."""

from __future__ import annotations

from contextlib import closing, contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING

import pyarrow as pa

from mediparse.domain.extraction_reference import Entity
from mediparse.domain.extraction_scope import EntityClass, ReferenceTable
from mediparse.infrastructure.duckdb_parquet import (
    SPILL_DIRECTORY,
    connect_views,
    duckdb_errors,
)
from mediparse.infrastructure.parquet_file import write_batches

if TYPE_CHECKING:
    from collections.abc import Generator, Mapping
    from pathlib import Path

    import duckdb

    from mediparse.domain.extraction_reference import ReferenceLabels
    from mediparse.domain.icd import RawCode

SCHEMA = pa.schema([
    pa.field(name, pa.string(), nullable=False)
    for name in ("note_id", "entity_class", "entity")
])
_CODE_SCHEMA = pa.schema([
    (name, pa.string())
    for name in ("icd_version", "icd_code", "entity_class", "entity")
])
_DRUG_SCHEMA = pa.schema([
    (name, pa.string()) for name in ("drug", "entity_class", "entity")
])


@dataclass(frozen=True, kw_only=True)
class DuckDbReference:
    """Zdroj reference nad kohortou a čtyřmi strukturovanými tabulkami."""

    cohort: Path
    discharge: Path
    diagnoses: Path
    procedures: Path
    prescriptions: Path
    out: Path

    def connect(self) -> duckdb.DuckDBPyConnection:
        """Otevře pohledy se spillem vedle řádkových dat.

        Returns:
            Spojení vlastní volající.

        Raises:
            InvalidInputError: Vstupní tabulka chybí nebo není čitelná.
        """
        return connect_views(
            self.out.parent / SPILL_DIRECTORY,
            {
                "cohort": self.cohort,
                "discharge": self.discharge,
                "diagnoses_icd": self.diagnoses,
                "procedures_icd": self.procedures,
                "prescriptions": self.prescriptions,
            },
        )

    def codes(self, table: ReferenceTable) -> list[RawCode]:
        """Přečte odlišné dvojice ICD ve zdrojové tabulce.

        Returns:
            Surové hodnoty bez obsahu zpráv.
        """
        with (
            duckdb_errors(f"Tabulku {table.value} nelze číst"),
            closing(self.connect()) as con,
        ):
            return (
                con
                .table(table.value)
                .select("icd_version, icd_code")
                .distinct()
                .fetchall()
            )

    def drug_names(self) -> list[str | None]:
        """Přečte odlišné názvy předpisů.

        Returns:
            Surové názvy včetně NULL.
        """
        with (
            duckdb_errors("Tabulku prescriptions nelze číst"),
            closing(self.connect()) as con,
        ):
            return [
                row[0]
                for row in con.execute(
                    "SELECT DISTINCT drug FROM prescriptions"
                ).fetchall()
            ]

    @contextmanager
    def select(self, entities: ReferenceLabels) -> Generator[DuckDbSelectedReference]:
        """Spojí přiřazení entit s hospitalizacemi zpráv kohorty.

        Yields:
            Reference s agregáty před zápisem.
        """
        with closing(self.connect()) as con:
            with duckdb_errors(f"Referenci extrakce nelze sestavit z {self.cohort}"):
                con.execute(
                    "CREATE TEMP TABLE population AS SELECT c.note_id, d.hadm_id FROM cohort c LEFT JOIN discharge d USING (note_id)"
                )
                notes = con.execute("SELECT count(*) FROM cohort").fetchall()[0][0]
                unmatched = con.execute(
                    "SELECT count(DISTINCT note_id) FROM population WHERE hadm_id IS NULL"
                ).fetchall()[0][0]
                queries = []
                for table, codes in entities.codes.items():
                    name = f"{table.value}_labels"
                    con.register(
                        name,
                        pa.Table.from_pylist(
                            [
                                {
                                    "icd_version": version,
                                    "icd_code": code,
                                    "entity_class": cls,
                                    "entity": key,
                                }
                                for (version, code), cls, key in _label_rows(codes)
                            ],
                            schema=_CODE_SCHEMA,
                        ),
                    )
                    joined = (
                        con
                        .table("population")
                        .join(con.table(table.value), "hadm_id")
                        .join(con.table(name), "icd_version, icd_code")
                    )
                    queries.append(
                        joined.select("note_id, entity_class, entity").sql_query()
                    )
                drug_rows = [
                    {
                        "drug": name,
                        "entity_class": cls,
                        "entity": key,
                    }
                    for name, cls, key in _label_rows(entities.drugs)
                ]
                con.register(
                    "drug_labels", pa.Table.from_pylist(drug_rows, schema=_DRUG_SCHEMA)
                )
                queries.append(
                    "SELECT p.note_id, l.entity_class, l.entity FROM population p JOIN prescriptions i USING (hadm_id) JOIN drug_labels l ON i.drug = l.drug"
                )
                con.execute("CREATE TEMP TABLE reference AS " + " UNION ".join(queries))
                counts = _counts(con)
            yield DuckDbSelectedReference(con, self.out, notes, unmatched, counts)


@dataclass(frozen=True)
class DuckDbSelectedReference:
    """Materializovaná reference otevřeného spojení."""

    connection: duckdb.DuckDBPyConnection
    out: Path
    notes: int
    unmatched_notes: int
    counts: Mapping[Entity, int]

    def write(self) -> None:
        """Zapíše jedinečné dvojice zprávy a entity v pevném pořadí.

        Raises:
            InvalidInputError: Zápis reference selhal.
        """
        with duckdb_errors("Referenci extrakce nelze zapsat", output=self.out):
            reader = self.connection.sql(
                "SELECT * FROM reference ORDER BY note_id, entity_class, entity"
            ).to_arrow_reader(4096)
            write_batches(self.out, (batch.cast(SCHEMA) for batch in reader), SCHEMA)


def _label_rows[K](labels: Mapping[K, frozenset[Entity]]) -> list[tuple[K, str, str]]:
    return [
        (raw, entity.entity_class.value, entity.key)
        for raw, assigned in labels.items()
        for entity in assigned
    ]


def _counts(con: duckdb.DuckDBPyConnection) -> dict[Entity, int]:
    return {
        Entity(EntityClass(cls), key): count
        for cls, key, count in con.execute(
            "SELECT entity_class, entity, count(*) FROM reference GROUP BY ALL"
        ).fetchall()
    }
