"""Use case převodu tabulky MIMIC: výsledek se porovná s inventářem."""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from unittest.mock import Mock

import pytest

from mediparse.application.mimic_parquet import MimicParquetConversion
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.mimic_table import TableShape

SHAPE = TableShape(records=3, columns=("a", "b"))


@dataclass(frozen=True)
class _Fixed:
    shape: TableShape
    digest: str = "a" * 64

    @property
    def target(self) -> str:
        return "parquet"

    def sha256(self) -> str:
        return self.digest

    def read(self) -> TableShape:
        return self.shape

    def convert(self) -> TableShape:
        return self.shape


def _conversion(
    inventory: TableShape, converted: TableShape, digest: str = "a" * 64
) -> MimicParquetConversion:
    table = Mock(source="table.csv")
    table.sha256.return_value = digest
    return MimicParquetConversion(_Fixed(inventory), _Fixed(converted), table, Mock())


def test_matching_shape_is_returned(caplog: pytest.LogCaptureFixture) -> None:
    """Soulad s inventářem vrací tvar převedené tabulky."""
    caplog.set_level(logging.INFO)
    assert _conversion(SHAPE, SHAPE).run() == SHAPE
    assert caplog.messages == ["table.csv: 3 záznamů v parquet"]


def test_different_record_count_is_refused() -> None:
    """Jiný počet záznamů je chyba vstupu a hláška nese obě čísla."""
    converted = TableShape(records=2, columns=SHAPE.columns)
    with pytest.raises(InvalidInputError, match=r"2 záznamů.*3"):
        _conversion(SHAPE, converted).run()


@pytest.mark.parametrize("columns", [("a", "c"), ("b", "a"), ("a",)])
def test_different_columns_are_refused(columns: tuple[str, ...]) -> None:
    """Jiné sloupce i jiné pořadí jsou chyba vstupu."""
    converted = TableShape(records=SHAPE.records, columns=columns)
    with pytest.raises(InvalidInputError, match="sloupce"):
        _conversion(SHAPE, converted).run()


def test_matching_csv_digest_writes_inventory_digest() -> None:
    """Shodné CSV zapíše otisk inventáře do provenance."""
    sink = Mock()
    conversion = replace(_conversion(SHAPE, SHAPE), provenance=sink)
    conversion.run()
    sink.write.assert_called_once_with("a" * 64)


def test_changed_csv_is_refused_without_provenance() -> None:
    """Změněné CSV se odmítne bez zápisu provenance."""
    sink = Mock()
    conversion = replace(_conversion(SHAPE, SHAPE, "b" * 64), provenance=sink)
    with pytest.raises(
        InvalidInputError,
        match=r"^Soubor table.csv se od validace změnil; spusťte validaci znovu\.$",
    ):
        conversion.run()
    sink.write.assert_not_called()


def test_shape_mismatch_precedes_csv_digest() -> None:
    """Vadný tvar odmítne převod ještě před čtením otisku CSV."""
    table, sink = Mock(), Mock()
    table.sha256.side_effect = AssertionError("Otisk se nesmí číst.")
    conversion = MimicParquetConversion(
        _Fixed(SHAPE), _Fixed(TableShape(records=2, columns=("a", "b"))), table, sink
    )
    with pytest.raises(InvalidInputError, match=r"2 záznamů.*3"):
        conversion.run()
    table.sha256.assert_not_called()
    sink.write.assert_not_called()
