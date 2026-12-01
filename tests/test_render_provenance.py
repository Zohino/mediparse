"""Provenance renderu zachovává pořadí a rozlišuje syntetický původ."""

from unittest.mock import Mock

import pytest

from mediparse.application.render_provenance import RenderProvenance
from mediparse.domain.environment import Environment, SourceRevision
from mediparse.domain.mimic_table import TableProvenance
from mediparse.domain.synthetic_marker import SyntheticMarker


def test_verified_tables_have_ordered_provenance() -> None:
    """Pořadí tabulek a klíčů odpovídá původnímu výstupu renderu."""
    environment, lock, origin, tables, sink = (Mock() for _ in range(5))
    environment.capture.return_value = Environment(
        source=SourceRevision(commit="c" * 40, dirty=True),
        packages={"python": "3.13.0", "duckdb": "1.0.0"},
    )
    lock.sha256.return_value = "l" * 64
    origin.read.return_value = None
    tables.read.return_value = {
        "a": TableProvenance(source="a.csv", source_sha256="a" * 64, sha256="b" * 64),
        "b": TableProvenance(source="b.csv", source_sha256="c" * 64, sha256="d" * 64),
    }
    RenderProvenance(environment, lock, origin, tables, sink).run()
    assert list(sink.write.call_args.args[0].items()) == [
        ("commit", "c" * 40),
        ("dirty", "true"),
        ("pixi_lock_sha256", "l" * 64),
        ("data_source", "tabulky parquet ověřené proti vazbě na otisky CSV"),
        ("csv_sha256 a", "a" * 64),
        ("parquet_sha256 a", "b" * 64),
        ("csv_sha256 b", "c" * 64),
        ("parquet_sha256 b", "d" * 64),
        ("python", "3.13.0"),
        ("duckdb", "1.0.0"),
    ]


@pytest.mark.parametrize(
    ("prefix", "source"),
    [("X", "syntetické tabulky (prefix X)"), (None, "syntetické tabulky")],
)
def test_marker_skips_table_verification(prefix: str | None, source: str) -> None:
    """Značka syntetiky vylučuje čtení vazeb na CSV."""
    environment, lock, origin, tables, sink = (Mock() for _ in range(5))
    environment.capture.return_value = Environment(
        source=SourceRevision(commit="c" * 40, dirty=True), packages={}
    )
    lock.sha256.return_value = "l" * 64
    origin.read.return_value = SyntheticMarker(prefix=prefix, rows=3)
    tables.read.side_effect = AssertionError("Tabulky se nesmí číst.")
    RenderProvenance(environment, lock, origin, tables, sink).run()
    assert sink.write.call_args.args[0]["data_source"] == source
    tables.read.assert_not_called()
