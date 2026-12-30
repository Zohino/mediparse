"""Ověření vstupů a publikace agregované evaluace extrakce."""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from mediparse.application.extraction_lineage import ensure_extraction_lineage
from mediparse.domain.assertion import AssertionStatus
from mediparse.domain.extraction_entity import Entity, selected_entities
from mediparse.domain.extraction_evaluation import (
    RULES_METHOD,
    ExtractionEvaluationManifest,
    entity_agreements,
    method_overlaps,
    summarize_agreements,
)
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.run_manifest import ensure_lineage

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from mediparse.application.ports.provenance import (
        Artifact,
        EnvironmentSource,
        LoadedInput,
        ManifestSink,
    )
    from mediparse.domain.extraction_evaluation import (
        CategoryAgreement,
        EntityAgreement,
        Overlap,
        PairCount,
    )
    from mediparse.domain.extraction_reference import ReferenceManifest
    from mediparse.domain.extraction_scope import EntitySelection, ExtractionCategories
    from mediparse.domain.note_slots import SlotManifest

logger = logging.getLogger(__name__)


class ExtractedPairs(Protocol):
    """Agregované dvojice všech cest a reference."""

    def read(self) -> Sequence[PairCount]:
        """Vrátí pouze součty bez identifikátorů zpráv."""


class SummarySink(Protocol):
    """Zápis souhrnů s otiskem výstupu."""

    def write(self, rows: Sequence[CategoryAgreement]) -> str:
        """Zapíše souhrny a vrátí SHA-256 souboru."""


class EntitiesSink(Protocol):
    """Zápis souladu jednotlivých entit s otiskem výstupu."""

    def write(self, rows: Sequence[EntityAgreement]) -> str:
        """Zapíše entity a vrátí SHA-256 souboru."""


class OverlapsSink(Protocol):
    """Zápis průniků cest s otiskem výstupu."""

    def write(self, rows: Sequence[Overlap]) -> str:
        """Zapíše průniky a vrátí SHA-256 souboru."""


@dataclass(frozen=True)
class MethodSlots:
    """Tabulka jedné cesty se svým manifestem."""

    slots: Artifact
    manifest: LoadedInput[SlotManifest]


@dataclass(frozen=True, kw_only=True)
class ExtractionEvaluationRun:
    """Kontroly společného původu a součtů před zápisem metrik."""

    methods: Mapping[str, MethodSlots]
    reference: Artifact
    reference_manifest: LoadedInput[ReferenceManifest]
    discharge: Artifact
    diagnoses: Artifact
    lexicon: Artifact
    categories: LoadedInput[ExtractionCategories]
    selection: LoadedInput[EntitySelection]
    pairs: ExtractedPairs
    summary: SummarySink
    entities: EntitiesSink
    overlaps: OverlapsSink
    manifest: ManifestSink[ExtractionEvaluationManifest]
    environment: EnvironmentSource

    def run(self) -> None:
        """Ověří manifesty před čtením dvojic a součty před zápisem výstupů.

        Raises:
            InvalidInputError: Původ, zapojení cest nebo počty nesouhlasí.
        """
        manifests = {
            method: inputs.manifest.read().value
            for method, inputs in self.methods.items()
        }
        if RULES_METHOD not in manifests:
            msg = "Chybí cesta rules."
            raise InvalidInputError(msg)
        rules = manifests[RULES_METHOD]
        if rules.excluded_sections:
            msg = "Cesta rules musí mít prázdné excluded_sections."
            raise InvalidInputError(msg)
        reference = self.reference_manifest.read().value
        reference_sha256 = self.reference.sha256()
        categories = self.categories.read()
        selection = self.selection.read()
        digests = {
            method: inputs.slots.sha256() for method, inputs in self.methods.items()
        }
        configs = {
            "lexicon": self.lexicon.sha256(),
            "categories": categories.sha256,
            "selection": selection.sha256,
        }
        for method, slots in manifests.items():
            if method != RULES_METHOD and not (
                slots.mentions_sha256 or slots.excluded_sections
            ):
                msg = f"Cesta {method} nemá mentions_sha256 ani excluded_sections."
                raise InvalidInputError(msg)
            ensure_extraction_lineage(
                slots=slots,
                slots_sha256=digests[method],
                reference=reference,
                reference_sha256=reference_sha256,
                configs=configs,
            )
            ensure_lineage(
                slots,
                {"configs_sha256": rules.configs_sha256, "notes": reference.notes},
                subject=f"Manifest cesty {method} neodpovídá evaluaci",
            )
        sources = {
            "discharge": self.discharge.sha256(),
            "diagnoses_icd": self.diagnoses.sha256(),
        }
        for name, digest in sources.items():
            if name not in reference.sources:
                msg = f"Manifest reference nemá zdroj {name}."
                raise InvalidInputError(msg)
            ensure_lineage(
                reference.sources[name],
                {"sha256": digest},
                subject=f"Zdroj {name} neodpovídá referenci",
            )
        pairs = self.pairs.read()
        _ensure_counts(pairs, manifests, reference)
        selected = selected_entities(selection.value)
        entities = entity_agreements(
            pairs,
            tuple(self.methods),
            {
                Entity(cls, key)
                for cls, counts in reference.counts.items()
                for key in counts
            },
            categories.value,
            selected,
        )
        ablations = tuple(
            method for method, slots in manifests.items() if slots.excluded_sections
        )
        overlaps = method_overlaps(
            pairs,
            tuple(method for method in self.methods if method not in ablations),
            categories.value,
            selected,
        )
        self.manifest.write(
            ExtractionEvaluationManifest(
                summary_sha256=self.summary.write(summarize_agreements(entities)),
                entities_sha256=self.entities.write(entities),
                overlaps_sha256=self.overlaps.write(overlaps),
                slots_sha256=digests,
                reference_sha256=reference_sha256,
                cohort_sha256=rules.cohort_sha256,
                discharge_sha256=sources["discharge"],
                diagnoses_icd_sha256=sources["diagnoses_icd"],
                configs_sha256=rules.configs_sha256,
                ablations=ablations,
                notes=reference.notes,
                environment=self.environment.capture(),
            )
        )
        logger.info(
            "Evaluace extrakce: %d zpráv, %d cest.", reference.notes, len(self.methods)
        )


def _ensure_counts(
    pairs: Sequence[PairCount],
    manifests: Mapping[str, SlotManifest],
    reference: ReferenceManifest,
) -> None:
    actual = Counter()
    coded = Counter()
    for pair in pairs:
        if any(
            found and RULES_METHOD not in found for found in (pair.found, pair.affirmed)
        ):
            msg = "Nálezy ani tvrzené dvojice nesmí být mimo pravidla rules."
            raise InvalidInputError(msg)
        for method in pair.found:
            status = (
                AssertionStatus.AFFIRMED
                if method in pair.affirmed
                else AssertionStatus.UNCERTAIN
            )
            actual[method, pair.category, pair.entity.key, status] += pair.pairs
        if pair.coded:
            coded[pair.entity] += pair.pairs
    expected = Counter({
        (method, category, key, status): count
        for method, slots in manifests.items()
        for category, entities in slots.counts.items()
        for key, statuses in entities.items()
        for status, count in statuses.items()
    })
    if actual != expected:
        msg = "Počty counts v manifestech cest neodpovídají tabulkám."
        raise InvalidInputError(msg)
    expected_coded = Counter({
        Entity(cls, key): count
        for cls, counts in reference.counts.items()
        for key, count in counts.items()
    })
    if coded != expected_coded:
        msg = "Počty counts v manifestu reference neodpovídají tabulce."
        raise InvalidInputError(msg)
