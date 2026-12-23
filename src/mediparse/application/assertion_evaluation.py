"""Měření pravidel asertace proti klinickým anotacím."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from mediparse.domain.assertion import AssertionClassifier, AssertionStatus
from mediparse.domain.assertion_evaluation import (
    AssertionEvaluationManifest,
    AssessedMention,
    EvaluationPart,
    NegationLabel,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mediparse.application.ports.experiment import PatientPartitioner, Scorer
    from mediparse.application.ports.provenance import (
        Artifact,
        EnvironmentSource,
        LoadedInput,
        ManifestSink,
    )
    from mediparse.domain.assertion import AssertionRules
    from mediparse.domain.assertion_evaluation import AnnotatedCorpus, AnnotatedNote
    from mediparse.domain.identity import SubjectId
    from mediparse.domain.seed import Seed

logger = logging.getLogger(__name__)


class AnnotatedNotes(Protocol):
    """Zdroj anotovaných zpráv s provenancí."""

    def read(self) -> AnnotatedCorpus:
        """Načte korpus a sloučí anotace stejných míst."""


class AssessedMentionSink(Protocol):
    """Soukromá tabulka porovnání anotací a stavů."""

    def write(self, mentions: Sequence[AssessedMention]) -> None:
        """Zapíše zmínky bez textů."""


@dataclass(frozen=True)
class AssertionEvaluationRun:
    """Rozdělení pacientů, klasifikace míst a zápis měření."""

    part: EvaluationPart
    seed: Seed
    config: Artifact
    rules: LoadedInput[AssertionRules]
    corpus: AnnotatedNotes
    partitioner: PatientPartitioner
    scorer: Scorer
    environment: EnvironmentSource
    sink: AssessedMentionSink
    mentions: Artifact
    manifest: ManifestSink[AssertionEvaluationManifest]

    def run(self) -> None:
        """Změří zvolenou část a zapíše agregáty s otisky vstupů."""
        rules = self.rules.read()
        corpus = self.corpus.read()
        patients = self._patients(corpus.notes)
        notes = tuple(note for note in corpus.notes if note.subject_id in patients)
        mentions = self._assessed(notes, rules.value)
        counts = {label: dict.fromkeys(AssertionStatus, 0) for label in NegationLabel}
        truth = []
        predicted = []
        for mention in mentions:
            counts[mention.label][mention.status] += 1
            if mention.label is not NegationLabel.UNSURE:
                truth.append(mention.label is NegationLabel.YES)
                predicted.append(mention.status is AssertionStatus.NEGATED)
        metrics = self.scorer.decision(truth, predicted)
        self.sink.write(mentions)
        manifest = AssertionEvaluationManifest(
            part=self.part,
            seed=self.seed,
            sources=dict(corpus.sources),
            config_sha256=self.config.sha256(),
            rules_sha256=rules.sha256,
            mentions_sha256=self.mentions.sha256(),
            environment=self.environment.capture(),
            notes=len({mention.note_row_id for mention in mentions}),
            patients=len({mention.subject_id for mention in mentions}),
            counts=counts,
            negation=metrics,
        )
        self.manifest.write(manifest)
        logger.info(
            "Asertace %s: %d zpráv, %d zmínek, F1 %.6f.",
            self.part.value,
            manifest.notes,
            len(mentions),
            metrics.f1,
        )

    def _patients(self, notes: Sequence[AnnotatedNote]) -> frozenset[SubjectId]:
        """Vybere pacienty zvolené části podle stratifikace zmínek.

        Returns:
            Pacienti ladicí nebo měřicí části.
        """
        # Jedna položka na místo, ne na zprávu: části se vyvažují počtem negací,
        # které jsou nahloučené v několika zprávách.
        subjects = []
        strata = []
        for note in notes:
            subjects.extend([note.subject_id] * len(note.labels))
            strata.extend(
                int(label is NegationLabel.YES) for label in note.labels.values()
            )
        parts = self.partitioner.partition(
            subjects, strata, len(EvaluationPart), self.seed
        )
        return dict(zip(EvaluationPart, parts, strict=True))[self.part]

    @staticmethod
    def _assessed(
        notes: Sequence[AnnotatedNote], rules: AssertionRules
    ) -> list[AssessedMention]:
        """Klasifikuje anotovaná místa vybraných zpráv.

        Returns:
            Klinické značky spojené s určenými stavy.
        """
        classifier = AssertionClassifier(rules)
        mentions = []
        for note in notes:
            # Zprávy nemají řádky, proto v nich nelze určit nadpisy oddílů.
            statuses = classifier.statuses(note.text, tuple(note.labels), ())
            mentions.extend(
                AssessedMention(note.note_row_id, note.subject_id, span, label, status)
                for (span, label), status in zip(
                    note.labels.items(), statuses, strict=True
                )
            )
        return mentions
