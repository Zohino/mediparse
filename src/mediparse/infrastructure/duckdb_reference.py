"""Spojení reference s kohortou v DuckDB a proudový zápis parquetu."""

from __future__ import annotations

from contextlib import closing, contextmanager, suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING

import duckdb
import pyarrow as pa

from mediparse.domain.extraction_reference import Entity
from mediparse.domain.extraction_scope import EntityClass, ReferenceTable
from mediparse.domain.inputs import InvalidInputError
from mediparse.infrastructure.duckdb_parquet import SPILL_DIRECTORY, create_parquet_view
from mediparse.infrastructure.parquet_file import write_batches

if TYPE_CHECKING:
    from collections.abc import Generator, Mapping
    from pathlib import Path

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


@contextmanager
def _reference_errors(message: str) -> Generator[None]:
    try:
        yield
    except InvalidInputError:
        raise
    except (duckdb.Error, OSError, ValueError) as error:
        # DuckDB může v textu chyby uvést hodnoty buněk; ven smí jen typ chyby.
        msg = f"{message}: {type(error).__name__}."
        raise InvalidInputError(msg) from None


@dataclass(frozen=True)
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
        spill = self.out.parent / SPILL_DIRECTORY
        spill.mkdir(parents=True, exist_ok=True)
        con = duckdb.connect(config={"temp_directory": str(spill)})
        try:
            for name, path in (
                ("cohort", self.cohort),
                ("discharge", self.discharge),
                ("diagnoses_icd", self.diagnoses),
                ("procedures_icd", self.procedures),
                ("prescriptions", self.prescriptions),
            ):
                create_parquet_view(con, name, path)
        except InvalidInputError:
            con.close()
            raise
        return con

    def codes(self, table: ReferenceTable) -> list[RawCode]:
        """Přečte odlišné dvojice ICD ve zdrojové tabulce.

        Returns:
            Surové hodnoty bez obsahu zpráv.
        """
        with (
            _reference_errors(f"Tabulku {table.value} nelze číst"),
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
            _reference_errors("Tabulku prescriptions nelze číst"),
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
        with (
            _reference_errors(f"Referenci extrakce nelze sestavit z {self.cohort}"),
            closing(self.connect()) as con,
        ):
            con.execute(
                "CREATE TEMP TABLE population AS SELECT c.note_id, d.hadm_id FROM cohort c LEFT JOIN discharge d USING (note_id)"
            )
            notes = con.execute("SELECT count(*) FROM cohort").fetchall()[0][0]
            unmatched = con.execute(
                "SELECT count(DISTINCT note_id) FROM population WHERE hadm_id IS NULL"
            ).fetchall()[0][0]
            queries = []
            for table, codes in entities.codes.items():
                con.register(
                    "code_labels",
                    pa.Table.from_pylist(
                        [
                            {
                                "icd_version": version,
                                "icd_code": code,
                                "entity_class": entity.entity_class.value,
                                "entity": entity.key,
                            }
                            for (version, code), assigned in codes.items()
                            for entity in assigned
                        ],
                        schema=_CODE_SCHEMA,
                    ),
                )
                joined = (
                    con
                    .table("population")
                    .join(con.table(table.value), "hadm_id")
                    .join(con.table("code_labels"), "icd_version, icd_code")
                )
                name = table.value + "_reference"
                joined.select("note_id, entity_class, entity").create("temp_" + name)
                queries.append(con.table("temp_" + name).sql_query())
            drug_rows = [
                {
                    "drug": name,
                    "entity_class": entity.entity_class.value,
                    "entity": entity.key,
                }
                for name, assigned in entities.drugs.items()
                for entity in assigned
            ]
            con.register(
                "drug_labels", pa.Table.from_pylist(drug_rows, schema=_DRUG_SCHEMA)
            )
            queries.append(
                "SELECT p.note_id, l.entity_class, l.entity FROM population p JOIN prescriptions i USING (hadm_id) JOIN drug_labels l ON i.drug = l.drug"
            )
            con.execute("CREATE TEMP TABLE reference AS " + " UNION ".join(queries))
            counts = {
                Entity(EntityClass(cls), key): count
                for cls, key, count in con.execute(
                    "SELECT entity_class, entity, count(*) FROM reference GROUP BY ALL"
                ).fetchall()
            }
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
        try:
            reader = self.connection.sql(
                "SELECT * FROM reference ORDER BY note_id, entity_class, entity"
            ).to_arrow_reader(4096)
            write_batches(self.out, (batch.cast(SCHEMA) for batch in reader), SCHEMA)
        except (duckdb.Error, OSError, ValueError) as error:
            with suppress(OSError):
                self.out.unlink(missing_ok=True)
            # Text výjimky může nést hodnoty buněk, proto zveřejníme jen typ.
            msg = f"Referenci extrakce nelze zapsat: {type(error).__name__}."
            raise InvalidInputError(msg) from None
