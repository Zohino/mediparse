"""Průchod kohortou a publikace rozboru vrstev extrakce."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from mediparse.application.extraction_lineage import (
    ensure_method_lineage,
    rules_manifest,
)
from mediparse.domain.extraction_entity import selected_entities
from mediparse.domain.extraction_errors import ExtractionErrorsManifest, error_counts
from mediparse.domain.run_manifest import ensure_lineage

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping, Sequence
    from collections.abc import Set as AbstractSet

    from mediparse.application.extraction_lineage import MethodSlots
    from mediparse.application.ports.extraction import MentionSource
    from mediparse.application.ports.provenance import (
        Artifact,
        EnvironmentSource,
        LoadedInput,
        ManifestSink,
    )
    from mediparse.domain.extraction_entity import Entity
    from mediparse.domain.extraction_errors import (
        CueCount,
        ErrorCount,
        ExpressionCount,
        PairEvidence,
    )
    from mediparse.domain.extraction_reference import ReferenceManifest
    from mediparse.domain.extraction_scope import EntityClass
    from mediparse.domain.note_slots import MentionEvidence, SlotRules

logger = logging.getLogger(__name__)


class EvidenceSink(Protocol):
    """Proudový zápis soukromých dokladů."""

    def write(self, rows: Iterable[MentionEvidence]) -> str:
        """Zapíše doklady a vrátí jejich otisk."""


class ErrorEvidence(Protocol):
    """Agregace dokladů bez identifikátorů zpráv."""

    def read(
        self, verified: Mapping[EntityClass, str], selected: AbstractSet[Entity]
    ) -> tuple[Sequence[PairEvidence], Sequence[ExpressionCount], Sequence[CueCount]]:
        """Vrátí agregáty dvojic, výrazů a signálů."""


class ErrorsSink(Protocol):
    """Zápis příčin podle vrstev."""

    def write(self, rows: Sequence[ErrorCount]) -> str:
        """Zapíše součty a vrátí otisk."""


class ExpressionsSink(Protocol):
    """Zápis součtů výrazů slovníku."""

    def write(self, rows: Sequence[ExpressionCount]) -> str:
        """Zapíše součty a vrátí otisk."""


class CuesSink(Protocol):
    """Zápis součtů rozhodujících signálů."""

    def write(self, rows: Sequence[CueCount]) -> str:
        """Zapíše součty a vrátí otisk."""


@dataclass(frozen=True, kw_only=True)
class ExtractionErrorsRun:
    """Ověření vstupů před texty a souladu pravidel před publikací."""

    methods: Mapping[str, MethodSlots]
    reference: Artifact
    reference_manifest: LoadedInput[ReferenceManifest]
    cohort: Artifact
    configs: Mapping[str, Artifact]
    rules: SlotRules
    source: MentionSource
    evidence_sink: EvidenceSink
    evidence: ErrorEvidence
    errors: ErrorsSink
    expressions: ExpressionsSink
    cues: CuesSink
    manifest: ManifestSink[ExtractionErrorsManifest]
    environment: EnvironmentSource

    def run(self) -> None:
        """Ověří původ, zapíše doklady a po kontrole zveřejní agregáty."""
        manifests = {
            method: inputs.manifest.read().value
            for method, inputs in self.methods.items()
        }
        rules = rules_manifest(manifests)
        reference = self.reference_manifest.read().value
        reference_digest = self.reference.sha256()
        digests = {
            method: inputs.slots.sha256() for method, inputs in self.methods.items()
        }
        configs = {name: artifact.sha256() for name, artifact in self.configs.items()}
        ensure_method_lineage(manifests, digests, reference, reference_digest, configs)
        cohort = self.cohort.sha256()
        ensure_lineage(
            rules, {"cohort_sha256": cohort}, subject="Kohorta neodpovídá pravidlům"
        )
        notes = 0

        def records() -> Iterator[MentionEvidence]:
            nonlocal notes
            for found in self.source.notes():
                notes += 1
                yield from self.rules.evidence(found.note_id, found.text, found.terms)
                if notes % 50_000 == 0:
                    logger.info("Rozbor chyb extrakce: zpracováno %d zpráv.", notes)

        evidence_digest = self.evidence_sink.write(records())
        selected = selected_entities(self.rules.selection)
        pairs, expressions, cues = self.evidence.read(
            self.rules.categories.verified, selected
        )
        errors = error_counts(pairs, tuple(self.methods), selected)
        self.manifest.write(
            ExtractionErrorsManifest(
                errors_sha256=self.errors.write(errors),
                expressions_sha256=self.expressions.write(expressions),
                cues_sha256=self.cues.write(cues),
                evidence_sha256=evidence_digest,
                slots_sha256=digests,
                reference_sha256=reference_digest,
                cohort_sha256=cohort,
                configs_sha256=configs,
                notes=notes,
                environment=self.environment.capture(),
            )
        )
        logger.info(
            "Rozbor chyb extrakce: %d zpráv, %d cest.", notes, len(self.methods)
        )
