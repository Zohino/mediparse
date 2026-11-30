"""Orchestrace kohorty a její provenance."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from mediparse.application.cohort import CohortMaterialization
from mediparse.domain.cohort import CohortManifest

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mediparse.application.ports.corpus import CohortSource
    from mediparse.application.ports.provenance import (
        Artifact,
        EnvironmentSource,
        LoadedInput,
        ManifestSink,
    )
    from mediparse.domain.cohort import InputCorpusRule
    from mediparse.domain.icd import DiagnosisCodes
    from mediparse.domain.mimic_table import TableProvenance

logger = logging.getLogger(__name__)


class CohortSources(Protocol):
    """Zdroje kohorty podle pravidla vstupního korpusu."""

    def connect(self, *, min_chars: int) -> CohortSource:
        """Složí zdroj s minimální délkou zprávy."""


class TableSources(Protocol):
    """Provenance ověřených vstupních tabulek."""

    def read(self) -> Mapping[str, TableProvenance]:
        """Ověří a vrátí vazby vstupních tabulek."""


@dataclass(frozen=True)
class CohortRun:
    """Načtení pravidel, materializace a záznam kohorty."""

    codes: LoadedInput[DiagnosisCodes]
    rule: LoadedInput[InputCorpusRule]
    tables: TableSources
    environment: EnvironmentSource
    sources: CohortSources
    cohort_file: Artifact
    manifest: ManifestSink[CohortManifest]

    def run(self) -> None:
        """Ověří vstupy, zapíše kohortu a její manifest."""
        codes = self.codes.read()
        rule = self.rule.read()
        sources = self.tables.read()
        environment = self.environment.capture()
        result = CohortMaterialization(
            self.sources.connect(min_chars=rule.value.min_chars)
        ).run(codes.value)
        self.manifest.write(
            CohortManifest(
                cohort_sha256=self.cohort_file.sha256(),
                config_sha256=codes.sha256,
                input_corpus_sha256=rule.sha256,
                sources=dict(sources),
                environment=environment,
                counts=result.counts,
                invalid_codes=result.invalid_codes,
            ),
        )
        logger.info(
            "Kohorta: %d zpráv a %d pacientů v %s, neplatných kódů %d.",
            result.counts.funnel[-1].notes,
            result.counts.funnel[-1].patients,
            self.cohort_file.source,
            result.invalid_codes,
        )
