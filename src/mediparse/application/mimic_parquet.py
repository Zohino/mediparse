"""Use case převodu tabulky MIMIC na parquet: tvar i otisk CSV musí odpovídat inventáři validace, pak se zapíše provenance."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from mediparse.domain.inputs import InvalidInputError

if TYPE_CHECKING:
    from mediparse.application.ports.provenance import Artifact
    from mediparse.domain.mimic_table import TableShape


logger = logging.getLogger(__name__)


class ValidationInventory(Protocol):
    """Tvar a otisk CSV zjištěné validací."""

    def read(self) -> TableShape:
        """Přečte tvar tabulky."""

    def sha256(self) -> str:
        """Přečte otisk CSV zaznamenaný při validaci."""


class TableProvenanceSink(Protocol):
    """Zápis vazby převedené tabulky na zdrojové CSV."""

    def write(self, source_sha256: str) -> None:
        """Zapíše provenanci se zdrojovým otiskem."""


class TableConverter(Protocol):
    """Převod tabulky, který vrací tvar toho, co zapsal."""

    @property
    def target(self) -> str:
        """Vrátí cestu výsledku pro log."""

    def convert(self) -> TableShape:
        """Převede tabulku a vrátí tvar výsledku."""


@dataclass(frozen=True)
class MimicParquetConversion:
    """Převod tabulky ověřený proti inventáři (záznamy, sloupce, otisk CSV) se zápisem provenance."""

    inventory: ValidationInventory
    converter: TableConverter
    table: Artifact
    provenance: TableProvenanceSink

    def run(self) -> TableShape:
        """Převede tabulku, ověří tvar i otisk a zapíše provenanci.

        Returns:
            Tvar převedené tabulky.

        Raises:
            InvalidInputError: Počet záznamů, sloupce nebo otisk CSV se liší od inventáře.
        """
        expected = self.inventory.read()
        actual = self.converter.convert()
        if actual.records != expected.records:
            msg = (
                f"Převod zapsal {actual.records} záznamů, inventář uvádí "
                f"{expected.records}."
            )
            raise InvalidInputError(msg)
        if actual.columns != expected.columns:
            msg = (
                f"Hlavička souboru má sloupce {', '.join(actual.columns)}, "
                f"inventář uvádí {', '.join(expected.columns)}."
            )
            raise InvalidInputError(msg)
        source_sha256 = self.inventory.sha256()
        # CSV mohlo být vyměněno se starším mtime, kdy Snakemake inventář znovu nevytvoří.
        if self.table.sha256() != source_sha256:
            msg = f"Soubor {self.table.source} se od validace změnil; spusťte validaci znovu."
            raise InvalidInputError(msg)
        self.provenance.write(source_sha256)
        logger.info(
            "%s: %d záznamů v %s",
            self.table.source,
            actual.records,
            self.converter.target,
        )
        return actual
