"""Měření nesouladu textu a tabulky nad ověřenými agregáty kohorty."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from mediparse.domain.extraction_entity import Entity, selected_entities
from mediparse.domain.run_manifest import ensure_lineage
from mediparse.domain.text_table_gap import (
    GapScope,
    TextTableGapManifest,
    entity_gaps,
    summarize_gaps,
)

if TYPE_CHECKING:
    from mediparse.application.ports.provenance import (
        Artifact,
        EnvironmentSource,
        LoadedInput,
        ManifestSink,
    )
    from mediparse.domain.extraction_reference import ReferenceManifest
    from mediparse.domain.extraction_scope import EntitySelection, ExtractionCategories
    from mediparse.domain.note_slots import SlotManifest
    from mediparse.domain.text_table_gap import SharedCounts

logger = logging.getLogger(__name__)


class SharedEntities(Protocol):
    """Průniky entit obou zdrojů a deduplikované počty celých zpráv."""

    def read(self) -> SharedCounts:
        """Přečte agregáty bez textů a identifikátorů zpráv."""


@dataclass(frozen=True, kw_only=True)
class TextTableGapRun:
    """Ověření společného původu a zápis obou směrů nesouladu."""

    slots: Artifact
    reference: Artifact
    slots_manifest: LoadedInput[SlotManifest]
    reference_manifest: LoadedInput[ReferenceManifest]
    lexicon: Artifact
    categories: LoadedInput[ExtractionCategories]
    selection: LoadedInput[EntitySelection]
    shared: SharedEntities
    environment: EnvironmentSource
    manifest: ManifestSink[TextTableGapManifest]

    def run(self) -> None:
        """Odmítne smíšené vstupy před čtením tabulek a zapíše veřejný souhrn."""
        slots = self.slots_manifest.read().value
        reference = self.reference_manifest.read().value
        categories = self.categories.read()
        selection = self.selection.read()
        slots_sha256 = self.slots.sha256()
        reference_sha256 = self.reference.sha256()
        ensure_lineage(
            slots,
            {
                "slots_sha256": slots_sha256,
                "configs_sha256": {
                    **slots.configs_sha256,
                    "lexicon": self.lexicon.sha256(),
                    "categories": categories.sha256,
                    "selection": selection.sha256,
                },
            },
            subject="Manifest entit z textu neodpovídá vstupům",
        )
        ensure_lineage(
            reference,
            {
                "reference_sha256": reference_sha256,
                "cohort_sha256": slots.cohort_sha256,
                "terms_sha256": slots.configs_sha256.get("terms"),
                "candidates_sha256": slots.configs_sha256.get("candidates"),
            },
            subject="Manifest reference neodpovídá entitám z textu",
        )
        entities = entity_gaps(
            slots=slots,
            reference=reference,
            categories=categories.value,
            shared=self.shared.read(),
        )
        scopes = {
            GapScope.CANDIDATES: {
                Entity(cls, key)
                for cls, counts in reference.counts.items()
                for key in counts
            },
            GapScope.SELECTED: selected_entities(selection.value),
        }
        self.manifest.write(
            TextTableGapManifest(
                slots_sha256=slots_sha256,
                reference_sha256=reference_sha256,
                cohort_sha256=slots.cohort_sha256,
                configs_sha256=slots.configs_sha256,
                environment=self.environment.capture(),
                notes=reference.notes,
                summary={
                    scope: summarize_gaps(entities, categories.value, chosen)
                    for scope, chosen in scopes.items()
                },
                entities=entities,
            )
        )
        logger.info(
            "Nesoulad textu a tabulky: %d zpráv, %d entit.",
            reference.notes,
            sum(len(counts) for counts in entities.values()),
        )
