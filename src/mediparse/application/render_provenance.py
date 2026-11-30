"""Složení provenance renderu EDA bez znalosti souborů."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mediparse.application.ports.provenance import (
        Artifact,
        EnvironmentSource,
        ManifestSink,
        TableSources,
    )
    from mediparse.domain.synthetic_marker import SyntheticMarker


class SyntheticOrigin(Protocol):
    """Zdroj značky syntetického původu."""

    def read(self) -> SyntheticMarker | None:
        """Vrátí značku, nebo None pro neoznačené tabulky."""


@dataclass(frozen=True)
class RenderProvenance:
    """Zaznamená prostředí renderu a ověřený původ tabulek."""

    environment: EnvironmentSource
    lock: Artifact
    origin: SyntheticOrigin
    tables: TableSources
    sink: ManifestSink[Mapping[str, str]]

    def run(self) -> None:
        """Složí a zapíše záznam ve stabilním pořadí."""
        environment = self.environment.capture()
        details = {
            "commit": environment.source.commit,
            "dirty": str(environment.source.dirty).lower(),
            "pixi_lock_sha256": self.lock.sha256(),
        }
        marker = self.origin.read()
        if marker is not None:
            source = "syntetické tabulky"
            if marker.prefix is not None:
                source += f" (prefix {marker.prefix})"
            details["data_source"] = source
        else:
            details["data_source"] = "tabulky parquet ověřené proti vazbě na otisky CSV"
            for name, table in self.tables.read().items():
                details[f"csv_sha256 {name}"] = table.source_sha256
                details[f"parquet_sha256 {name}"] = table.sha256
        self.sink.write({**details, **environment.packages})
