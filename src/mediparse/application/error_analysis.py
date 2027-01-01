"""Jednoprůchodový rozbor klasifikace vůči kódům a zmínkám v textu."""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass
from itertools import chain, product
from typing import TYPE_CHECKING, NamedTuple, Protocol

from mediparse.application.predicted_rows import known_predictions, verified_predictions
from mediparse.domain.assertion import AssertionStatus
from mediparse.domain.classification_errors import (
    ErrorAnalysisManifest,
    MentionCount,
    Misclassification,
    VariantCount,
)
from mediparse.domain.clinical_text import (
    find_diagnosis_variants,
    normalize_clinical_text,
)
from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.mismatches import Mismatches, count_mismatches
from mediparse.domain.outcome import Outcome, outcome_of

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from mediparse.application.ports.corpus import NoteStream
    from mediparse.application.ports.extraction import MentionFinder
    from mediparse.application.ports.provenance import (
        Artifact,
        EnvironmentSource,
        ManifestSink,
    )
    from mediparse.application.predicted_rows import PredictedRow
    from mediparse.application.run_table import VerifiedRow
    from mediparse.domain.classification_errors import (
        DiagnosisMentions,
        StrongestMention,
    )
    from mediparse.domain.identity import RowId
    from mediparse.domain.run_table import RunRecord

logger = logging.getLogger(__name__)


class MentionCountSink(Protocol):
    """Zápis počtů podle zmínky s ověřeným původem."""

    def write(self, counts: Sequence[MentionCount]) -> None:
        """Zapíše veřejné agregáty v pořadí vstupů."""


class VariantCountSink(Protocol):
    """Zápis počtů podle varianty s ověřeným původem."""

    def write(self, counts: Sequence[VariantCount]) -> None:
        """Zapíše veřejné agregáty v pořadí vstupů."""


class MisclassificationSink(Protocol):
    """Zápis soukromých odkazů na chyby."""

    def write(self, errors: Sequence[Misclassification]) -> None:
        """Zapíše chyby bez textů zpráv."""


type MentionKey = tuple[RowId, Diagnosis, Outcome, AssertionStatus | None]
type VariantKey = tuple[RowId, Diagnosis, str, Outcome]


class NoteEvidence(NamedTuple):
    """Doklady diagnóz zprávy bez uchování jejího textu."""

    labels: frozenset[Diagnosis]
    mentions: dict[Diagnosis, StrongestMention]
    variants: frozenset[str]


class RowCounts(NamedTuple):
    """Rozklad jednoho řádku matice a jeho soukromé chyby."""

    mentions: Counter[MentionKey]
    variants: Counter[VariantKey]
    errors: list[Misclassification]


@dataclass(frozen=True, kw_only=True)
class ErrorAnalysis:
    """Rozklad výsledků podle nejsilnější zmínky a variant názvů."""

    rows: Sequence[PredictedRow]
    notes: NoteStream
    cohort_file: Artifact
    finder: MentionFinder
    mentions: DiagnosisMentions
    variants: Mapping[str, Diagnosis]
    configs: Mapping[str, Artifact]
    mention_sink: MentionCountSink
    variant_sink: VariantCountSink
    example_sink: MisclassificationSink
    mention_file: Artifact
    variant_file: Artifact
    example_file: Artifact
    environment: EnvironmentSource
    manifest: ManifestSink[ErrorAnalysisManifest]

    def run(self) -> None:
        """Ověří původ, spočítá rozklad a po kontrole metrik zapíše výstupy."""
        verified = verified_predictions(self.rows, self.cohort_file)
        configs = {key: file.sha256() for key, file in self.configs.items()}
        evidence = self._note_evidence()
        mentions: Counter[MentionKey] = Counter()
        variants: Counter[VariantKey] = Counter()
        errors = []
        for row, evaluated in zip(self.rows, verified, strict=True):
            counted = _count_row(row, evaluated, evidence, self.variants)
            mentions.update(counted.mentions)
            variants.update(counted.variants)
            errors.extend(counted.errors)
        records = tuple(row.records[0] for row in verified)
        self.mention_sink.write(_mention_counts(records, mentions))
        self.variant_sink.write(_variant_counts(records, variants, self.variants))
        self.example_sink.write(errors)
        first = verified[0].manifest.value
        self.manifest.write(
            ErrorAnalysisManifest(
                dataset_sha256=first.dataset_sha256,
                split_sha256=first.split_sha256,
                configs_sha256=configs,
                evaluation_manifests={
                    row.manifest.value.row_id: row.manifest.sha256 for row in verified
                },
                mentions_sha256=self.mention_file.sha256(),
                variants_sha256=self.variant_file.sha256(),
                examples_sha256=self.example_file.sha256(),
                environment=self.environment.capture(),
            )
        )
        logger.info(
            "Rozbor chyb: kohorta %d zpráv, %d chyb.", len(evidence), len(errors)
        )

    def _note_evidence(self) -> dict[str, NoteEvidence]:
        evidence = {}
        for number, note in enumerate(self.notes.stream(), 1):
            evidence[note.note_id] = NoteEvidence(
                note.labels,
                self.mentions.strongest(
                    note.note_id, note.text, self.finder.mentions(note.text)
                ),
                frozenset(
                    find_diagnosis_variants(
                        normalize_clinical_text(note.text), self.variants
                    )
                ),
            )
            if number % 50_000 == 0:
                logger.info("Rozbor chyb: zpracováno %d zpráv.", number)
        return evidence


def _count_row(
    row: PredictedRow,
    evaluated: VerifiedRow,
    evidence: Mapping[str, NoteEvidence],
    variants: Mapping[str, Diagnosis],
) -> RowCounts:
    row_id = evaluated.manifest.value.row_id
    counts = RowCounts(Counter(), Counter(), [])
    for prediction in chain.from_iterable(
        known_predictions(file, evidence) for file in row.predictions
    ):
        note = evidence[prediction.note_id]
        diagnosis = prediction.diagnosis
        outcome = outcome_of(
            coded=diagnosis in note.labels, predicted=prediction.predicted
        )
        mention = note.mentions.get(diagnosis)
        counts.mentions[
            row_id, diagnosis, outcome, mention.status if mention else None
        ] += 1
        counts.variants.update(
            (row_id, diagnosis, variant, outcome)
            for variant in note.variants
            if variants[variant] == diagnosis
        )
        if outcome in {Outcome.FALSE_POSITIVE, Outcome.FALSE_NEGATIVE}:
            counts.errors.append(
                Misclassification(
                    row_id,
                    prediction.fold,
                    prediction.note_id,
                    diagnosis,
                    outcome,
                    mention,
                    prediction.score,
                )
            )
    _ensure_metrics(evaluated, counts.mentions)
    return counts


def _ensure_metrics(row: VerifiedRow, counts: Counter[MentionKey]) -> None:
    for record in row.records:
        metrics = record.metrics
        totals: Counter[Outcome] = Counter()
        for outcome, status in product(Outcome, (*AssertionStatus, None)):
            totals[outcome] += counts[
                metrics.row_id, metrics.diagnosis, outcome, status
            ]
        if (
            count_mismatches((metrics,))
            != Mismatches(
                sum(totals.values()),
                totals[Outcome.FALSE_NEGATIVE],
                totals[Outcome.FALSE_POSITIVE],
            )
            or totals[Outcome.TRUE_POSITIVE] + totals[Outcome.FALSE_NEGATIVE]
            != metrics.test_positives
        ):
            msg = "Počty výsledků klasifikace neodpovídají ověřeným metrikám."
            raise InvalidInputError(msg)


def _mention_counts(
    records: Sequence[RunRecord], counts: Counter[MentionKey]
) -> list[MentionCount]:
    return [
        MentionCount(
            record.metrics.row_id,
            diagnosis,
            outcome,
            status,
            counts[record.metrics.row_id, diagnosis, outcome, status],
            record.evaluation_manifest_sha256,
            record.metrics_sha256,
            record.dataset_sha256,
            record.split_sha256,
        )
        for record, diagnosis, outcome, status in product(
            records, Diagnosis, Outcome, (*AssertionStatus, None)
        )
    ]


def _variant_counts(
    records: Sequence[RunRecord],
    counts: Counter[VariantKey],
    variants: Mapping[str, Diagnosis],
) -> list[VariantCount]:
    return [
        VariantCount(
            record.metrics.row_id,
            diagnosis,
            variant,
            outcome,
            counts[record.metrics.row_id, diagnosis, variant, outcome],
            record.evaluation_manifest_sha256,
            record.metrics_sha256,
            record.dataset_sha256,
            record.split_sha256,
        )
        for record, (variant, diagnosis), outcome in product(
            records, variants.items(), Outcome
        )
    ]
