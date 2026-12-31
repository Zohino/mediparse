"""Spočítání výrazů modelu mimo slovník s ověřením původu."""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.note_slots import link_counts
from mediparse.domain.run_manifest import ensure_lineage
from mediparse.domain.term_spelling import canonical_spelling
from mediparse.domain.unlinked_expressions import (
    ExpressionCounts,
    UnlinkedExpressionsManifest,
    is_publishable,
    publishable_notes,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping

    from mediparse.application.entity_extraction import (
        LinkedModelMentions,
        TaggedMentions,
    )
    from mediparse.application.ports.provenance import (
        Artifact,
        EnvironmentSource,
        LoadedInput,
        ManifestSink,
    )
    from mediparse.domain.model_mentions import MentionType
    from mediparse.domain.note_slots import SlotManifest
    from mediparse.domain.unlinked_expressions import ExpressionFrequency

logger = logging.getLogger(__name__)


class ExpressionsSink(Protocol):
    """Proudový výstup četností výrazů."""

    def write(self, rows: Iterable[ExpressionFrequency]) -> str:
        """Zapíše četnosti a vrátí otisk tabulky."""


@dataclass(frozen=True, kw_only=True)
class UnlinkedExpressionsRun:
    """Společné propojení úseků a oddělené soukromé i veřejné součty."""

    source: LinkedModelMentions
    tagged: TaggedMentions
    slots: LoadedInput[SlotManifest]
    cohort: Artifact
    configs: Mapping[str, Artifact]
    environment: EnvironmentSource
    all_sink: ExpressionsSink
    public_sink: ExpressionsSink
    manifest: ManifestSink[UnlinkedExpressionsManifest]

    def run(self) -> None:
        """Ověří vstupy a součty před zápisem obou tabulek i manifestu.

        Raises:
            InvalidInputError: Součty propojení nesouhlasí s extrakcí.
        """
        cohort = self.cohort.sha256()
        mentions = self.tagged.ensure_lineage(cohort_sha256=cohort)
        configs = {key: artifact.sha256() for key, artifact in self.configs.items()}
        slots = self.slots.read()
        ensure_lineage(
            slots.value,
            {
                "cohort_sha256": cohort,
                "mentions_sha256": mentions,
                "configs_sha256": slots.value.configs_sha256 | configs,
            },
            subject="Manifest extrakce neodpovídá výrazům mimo slovník",
        )
        environment = self.environment.capture()
        links: Counter[tuple[MentionType, bool]] = Counter()
        counts = ExpressionCounts()
        notes = 0
        for found in self.source.notes():
            notes += 1
            links.update(
                (link.mention.mention_type, link.linked) for link in found.links
            )
            counts.add(
                (
                    link.mention.mention_type,
                    canonical_spelling(
                        found.text[link.mention.span.start : link.mention.span.end]
                    ),
                )
                for link in found.links
                if not link.linked
            )
        totals = link_counts(links)
        if totals != slots.value.links:
            msg = "Manifest extrakce neodpovídá výrazům mimo slovník: links."
            raise InvalidInputError(msg)
        minimum = publishable_notes(notes)
        all_digest = self.all_sink.write(counts.frequencies())
        published = 0

        def public_rows() -> Iterator[ExpressionFrequency]:
            nonlocal published
            for row in counts.frequencies():
                if is_publishable(row, minimum):
                    published += 1
                    yield row

        public_digest = self.public_sink.write(public_rows())
        self.manifest.write(
            UnlinkedExpressionsManifest(
                all_expressions_sha256=all_digest,
                expressions_sha256=public_digest,
                mentions_sha256=mentions,
                cohort_sha256=cohort,
                slots_manifest_sha256=slots.sha256,
                configs_sha256=configs,
                environment=environment,
                notes=notes,
                minimum_notes=minimum,
                links=totals,
            )
        )
        logger.info(
            "Výrazy mimo slovník: %d zpráv, %d zveřejněných výrazů.", notes, published
        )
