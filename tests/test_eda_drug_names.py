"""Ruční orákulum převodu předpisů, kontrakt R a stráž vstupů."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from mediparse.domain.data_access import DataAccessError
from mediparse.domain.inputs import InvalidInputError
from mediparse.entrypoints.eda_drug_names import run
from mediparse.infrastructure.synthetic_marker import SyntheticMarker, write_marker
from tests.support import REPOSITORY

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def prescriptions(tmp_path: Path) -> Path:
    """Připraví označenou syntetickou tabulku názvů.

    Returns:
        Adresář tabulek.
    """
    path = tmp_path / "tables"
    path.mkdir()
    write_marker(path, SyntheticMarker(prefix="t", rows=9))
    pq.write_table(
        pa.table({
            "drug": [
                "ACETAMINOPHEN ",
                "Lasix 40 mg",
                "Furosemide",
                "Furosemide",
                "\u00a0Heparin",
                "Heparin Flush (10 units/ml)",
                "Unknownium",
                "",
                None,
            ]
        }),
        path / "prescriptions.parquet",
    )
    return path


def test_mapping_oracle_and_contract(
    prescriptions: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Převod zachová surové názvy a loguje jen počty 7 a 4."""
    with caplog.at_level(logging.INFO):
        run(prescriptions, REPOSITORY, tmp_path / "out", {"CLAUDECODE": "1"})
    actual = pq.read_table(tmp_path / "out/drug_names.parquet")
    assert actual.to_pylist() == [
        {"name": "ACETAMINOPHEN ", "entity": "acetaminophen"},
        {"name": "Furosemide", "entity": "furosemide"},
        {"name": "Lasix 40 mg", "entity": "furosemide"},
        {"name": "\u00a0Heparin", "entity": "heparin"},
    ]
    assert actual.equals(
        pq.read_table(REPOSITORY / "tests/fixtures/contracts/drug_names.parquet")
    )
    assert all(not field.nullable for field in actual.schema)
    assert caplog.messages == ["Názvy předpisů: 7; s entitou: 4."]
    assert "Unknownium" not in caplog.text
    assert "Lasix" not in caplog.text


@pytest.mark.parametrize("failure", ["private", "missing", "column"])
def test_invalid_input_before_output(
    prescriptions: Path, tmp_path: Path, failure: str
) -> None:
    """Stráž, chybějící tabulka a sloupec odmítnou vstup bez hodnot buněk."""
    if failure == "private":
        (prescriptions / "synthetic.json").unlink()
    elif failure == "missing":
        (prescriptions / "prescriptions.parquet").rename(
            prescriptions / "other.parquet"
        )
    else:
        pq.write_table(
            pa.table({"other": ["SYNTHETIC_CELL_CANARY"]}),
            prescriptions / "prescriptions.parquet",
        )
    with pytest.raises(
        DataAccessError if failure == "private" else InvalidInputError
    ) as error:
        run(prescriptions, REPOSITORY, tmp_path / "out", {"CLAUDECODE": "1"})
    if failure == "missing":
        assert str(error.value) == "V adresáři tabulek chybí prescriptions.parquet."
    elif failure == "column":
        assert str(error.value) == "Tabulku prescriptions nelze číst: BinderException."
        assert error.value.__cause__ is None
    assert "SYNTHETIC_CELL_CANARY" not in str(error.value)
    assert not (tmp_path / "out").exists()
