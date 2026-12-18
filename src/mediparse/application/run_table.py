"""Složení veřejné tabulky běhů z ověřených evaluací."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import chain
from typing import TYPE_CHECKING, Protocol

from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.run_table import RunRecord

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mediparse.application.ports.experiment import MetricsSource
    from mediparse.application.ports.provenance import Artifact, LoadedInput
    from mediparse.domain.digest import Loaded
    from mediparse.domain.run_manifest import EvaluationManifest


@dataclass(frozen=True)
class EvaluatedRow:
    """Manifest a metriky jedné evaluace s otiskem souboru."""

    manifest: LoadedInput[EvaluationManifest]
    metrics: MetricsSource
    metrics_file: Artifact


class RunSink(Protocol):
    """Zapisovač veřejných záznamů běhů."""

    def write(self, records: Sequence[RunRecord]) -> None:
        """Zapíše záznamy v pořadí vstupu."""


@dataclass(frozen=True)
class RunTable:
    """Ověření souladu vstupů a složení tabulky běhů."""

    rows: Sequence[EvaluatedRow]
    sink: RunSink

    def run(self) -> tuple[RunRecord, ...]:
        """Ověří evaluace a zapíše záznamy v pořadí vstupů.

        Returns:
            Zapsané záznamy.

        Raises:
            InvalidInputError: Nesoulad otisku, řádku, kohorty či splitu.
        """
        records = tuple(
            chain.from_iterable(item.records for item in verified_rows(self.rows))
        )
        self.sink.write(records)
        return records


@dataclass(frozen=True)
class VerifiedRow:
    """Ověřený manifest evaluace a záznamy jeho řádku."""

    manifest: Loaded[EvaluationManifest]
    records: tuple[RunRecord, ...]


def verified_rows(rows: Sequence[EvaluatedRow]) -> tuple[VerifiedRow, ...]:
    """Ověří otisky, jedinečnost řádků a společný dataset i split.

    Returns:
        Manifesty a záznamy v pořadí vstupů.

    Raises:
        InvalidInputError: Nesoulad otisku, řádku, kohorty či splitu.
    """
    seen = set()
    data = None
    verified = []
    for row in rows:
        loaded = row.manifest.read()
        manifest = loaded.value
        if manifest.metrics_sha256 != row.metrics_file.sha256():
            msg = f"Manifest {loaded.source}: nesouhlasí metrics_sha256."
            raise InvalidInputError(msg)
        if manifest.row_id in seen:
            msg = f"Opakovaný row_id: {manifest.row_id}."
            raise InvalidInputError(msg)
        seen.add(manifest.row_id)
        current = (manifest.dataset_sha256, manifest.split_sha256)
        if data is not None and current != data:
            msg = "Evaluace mají různý dataset_sha256 nebo split_sha256."
            raise InvalidInputError(msg)
        data = current
        records = []
        for metrics in row.metrics.read():
            if metrics.row_id != manifest.row_id:
                msg = f"Manifest {loaded.source}: metriky mají jiný row_id."
                raise InvalidInputError(msg)
            records.append(
                RunRecord(
                    metrics,
                    loaded.sha256,
                    manifest.metrics_sha256,
                    manifest.dataset_sha256,
                    manifest.split_sha256,
                    manifest.environment.source,
                )
            )
        verified.append(VerifiedRow(loaded, tuple(records)))
    return tuple(verified)
