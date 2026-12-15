"""Materializace referenčních entit a jejich provenance."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from mediparse.domain.extraction_reference import ReferenceLabels, ReferenceManifest
from mediparse.domain.extraction_scope import EntityClass, ReferenceTable
from mediparse.domain.icd import parse_raw_code
from mediparse.domain.inputs import InvalidInputError

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping
    from contextlib import AbstractContextManager

    from mediparse.application.ports.provenance import (
        Artifact,
        EnvironmentSource,
        LoadedInput,
        ManifestSink,
        TableSources,
    )
    from mediparse.domain.extraction_reference import Entity, ReferenceRules
    from mediparse.domain.icd import RawCode

logger = logging.getLogger(__name__)


class SelectedReference(Protocol):
    """Výběr reference s počty před zápisem."""

    @property
    def notes(self) -> int:
        """Vrátí počet zpráv kohorty."""

    @property
    def unmatched_notes(self) -> int:
        """Vrátí počet zpráv bez hospitalizace v discharge."""

    @property
    def counts(self) -> Mapping[Entity, int]:
        """Vrátí počty zpráv s jednotlivými entitami."""

    def write(self) -> None:
        """Zapíše vybranou referenci."""


class ReferenceSource(Protocol):
    """Zdroj odlišných hodnot a spojení strukturovaných tabulek s kohortou."""

    def codes(self, table: ReferenceTable) -> Iterable[RawCode]:
        """Vrátí odlišné dvojice verze a kódu z tabulky ICD."""

    def drug_names(self) -> Iterable[str | None]:
        """Vrátí odlišné názvy předpisů."""

    def select(
        self, entities: ReferenceLabels
    ) -> AbstractContextManager[SelectedReference]:
        """Spojí přiřazení hodnot k entitám se zprávami kohorty."""


@dataclass(frozen=True)
class ExtractionReferenceRun:
    """Ověření vstupů, přiřazení entit a zápis reference s manifestem."""

    rules: LoadedInput[ReferenceRules]
    candidates: Artifact
    icd: Mapping[str, Artifact]
    cohort: Artifact
    tables: TableSources
    environment: EnvironmentSource
    source: ReferenceSource
    reference: Artifact
    manifest: ManifestSink[ReferenceManifest]

    def run(self) -> None:
        """Zapíše referenci po kontrole hospitalizací všech zpráv.

        Raises:
            InvalidInputError: Některá zpráva kohorty nemá hospitalizaci.
        """
        rules = self.rules.read()
        candidates_hash = self.candidates.sha256()
        icd_hashes = {name: artifact.sha256() for name, artifact in self.icd.items()}
        cohort_hash = self.cohort.sha256()
        tables = self.tables.read()
        environment = self.environment.capture()
        labels, invalid = _labels(self.source, rules.value)
        with self.source.select(labels) as selected:
            if selected.unmatched_notes:
                msg = "Zprávy kohorty nemají odpovídající hospitalizaci v discharge."
                raise InvalidInputError(msg)
            counts = {
                cls: {
                    entity.key: selected.counts.get(entity, 0)
                    for entity in sorted(rules.value.candidates)
                    if entity.entity_class is cls
                }
                for cls in EntityClass
            }
            notes = selected.notes
            selected.write()
        self.manifest.write(
            ReferenceManifest(
                reference_sha256=self.reference.sha256(),
                cohort_sha256=cohort_hash,
                candidates_sha256=candidates_hash,
                terms_sha256=rules.sha256,
                icd_sha256=icd_hashes,
                sources=dict(tables),
                environment=environment,
                notes=notes,
                counts=counts,
                invalid_codes=invalid,
            )
        )
        logger.info(
            "Reference extrakce: %d zpráv, %d dvojic zprávy a entity.",
            notes,
            sum(sum(values.values()) for values in counts.values()),
        )


def _labels(
    source: ReferenceSource, rules: ReferenceRules
) -> tuple[ReferenceLabels, dict[str, int]]:
    codes = {}
    invalid = {}
    for table, assign in (
        (ReferenceTable.DIAGNOSES_ICD, rules.diagnosis_entities),
        (ReferenceTable.PROCEDURES_ICD, rules.procedure_entities),
    ):
        values = {}
        invalid[table.value] = 0
        for raw in source.codes(table):
            code = parse_raw_code(raw)
            if code is None:
                invalid[table.value] += 1
            else:
                values[raw] = assign(code)
        codes[table] = values
    return ReferenceLabels(
        codes, {name: rules.drug_entities(name) for name in source.drug_names()}
    ), invalid
