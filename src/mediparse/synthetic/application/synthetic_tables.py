"""Společný postup zápisu syntetických tabulek."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from mediparse.domain.mimic_table import TableShape
    from mediparse.domain.synthetic_marker import SyntheticMarker
    from mediparse.synthetic.application.ports.tables import SyntheticTableSink


def write_tables(
    sink: SyntheticTableSink,
    shapes: Mapping[str, TableShape],
    tables: Mapping[str, Sequence[Mapping[str, str | None]]],
    marker: SyntheticMarker,
) -> None:
    """Zapíše tabulky v pořadí vstupu a nakonec značku syntetiky."""
    for table, rows in tables.items():
        sink.write(table, shapes[table].columns, rows)
    sink.mark(marker)
