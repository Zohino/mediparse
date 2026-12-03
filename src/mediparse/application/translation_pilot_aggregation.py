"""Agregace pilotu překladu a záznam jeho provenance."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from mediparse.domain.run_manifest import TranslationPilotManifest
from mediparse.domain.translation_pilot import pilot_rows

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mediparse.application.ports.provenance import (
        Artifact,
        EnvironmentSource,
        ManifestSink,
    )
    from mediparse.domain.translation_pilot import PilotWorkdir, TranslationPilotRow


class PilotWorkdirs(Protocol):
    """Pracovní vstupy pilotu překladu."""

    def read(self) -> Sequence[PilotWorkdir]:
        """Načte vstupy pilotu."""


class PilotRowSink(Protocol):
    """Veřejné agregáty pilotu překladu."""

    def write(self, rows: Sequence[TranslationPilotRow]) -> None:
        """Zapíše agregáty pilotu."""


@dataclass(frozen=True)
class TranslationPilotAggregation:
    """Ověření pilotu, zachycení prostředí a zápis agregátů s manifestem."""

    workdirs: PilotWorkdirs
    table: PilotRowSink
    results: Artifact
    environment: EnvironmentSource
    manifest: ManifestSink[TranslationPilotManifest]

    def run(self) -> None:
        """Ověří vstupy a prostředí před zápisem agregátů a manifestu."""
        inputs = self.workdirs.read()
        rows = pilot_rows(inputs)
        environment = self.environment.capture()
        self.table.write(rows)
        first = inputs[0]
        self.manifest.write(
            TranslationPilotManifest(
                requests_sha256=tuple(workdir.requests_sha256 for workdir in inputs),
                outputs_sha256=tuple(workdir.outputs_sha256 for workdir in inputs),
                parts_sha256=tuple(workdir.parts_sha256 for workdir in inputs),
                model=first.model,
                revision=first.revision,
                translation_runs=tuple(
                    run for workdir in inputs for run in workdir.runs
                ),
                results_sha256=self.results.sha256(),
                environment=environment,
            ),
        )
