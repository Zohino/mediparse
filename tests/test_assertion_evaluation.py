"""Měření asertace proti ručnímu orákulu nad vymyšlenými zprávami."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, override

import pytest

from mediparse.application.assertion_evaluation import AssertionEvaluationRun
from mediparse.application.ports.experiment import PatientPartitioner
from mediparse.domain.assertion import AssertionStatus
from mediparse.domain.assertion_evaluation import (
    AnnotatedCorpus,
    AnnotatedNote,
    AssertionEvaluationManifest,
    AssessedMention,
    EvaluationPart,
    NegationLabel,
    merged_label,
)
from mediparse.domain.environment import Environment
from mediparse.domain.evaluation import DecisionMetrics
from mediparse.domain.mention_span import MentionSpan
from mediparse.infrastructure.assertion_rules_file import (
    ASSERTION_RULES_PATH,
    load_assertion_rules,
)
from mediparse.infrastructure.file_digest import LoadedFile
from mediparse.infrastructure.sklearn_metrics import SklearnScorer
from mediparse.infrastructure.sklearn_split import StratifiedGroupFolds
from tests.support import FixedArtifact, fixed_revision

if TYPE_CHECKING:
    from collections.abc import Sequence


@dataclass
class EvaluationMemory:
    """Korpus a zachycené výstupy use casu v paměti."""

    notes: tuple[AnnotatedNote, ...]
    mentions: Sequence[AssessedMention] = ()
    manifest: AssertionEvaluationManifest | None = None

    def read(self) -> AnnotatedCorpus:
        """Vrátí vymyšlený korpus.

        Returns:
            Zprávy s pevnými otisky.
        """
        return AnnotatedCorpus(
            self.notes, dict.fromkeys(("notes.csv", "labels.csv"), "a" * 64)
        )

    @staticmethod
    def capture() -> Environment:
        """Vrátí pevné prostředí.

        Returns:
            Prostředí testu.
        """
        return Environment(packages={}, source=fixed_revision())

    def write(self, mentions: Sequence[AssessedMention]) -> None:
        """Zachytí tabulku zmínek."""
        self.mentions = mentions


@dataclass(frozen=True)
class ManifestCapture:
    """Zachycení manifestu do společné paměti testu."""

    memory: EvaluationMemory

    def write(self, manifest: AssertionEvaluationManifest) -> None:
        """Uloží manifest k pozdějšímu ověření."""
        self.memory.manifest = manifest


@dataclass(frozen=True)
class FixedPartitions(PatientPartitioner):
    """Pevné přiřazení pro ruční výpočet metrik."""

    @staticmethod
    @override
    def partition(
        subjects: Sequence[int], strata: Sequence[int], parts: int, seed: int
    ) -> tuple[frozenset[int], ...]:
        """Vrátí pevné části.

        Returns:
            Pacient jedna a pacient dva samostatně.
        """
        return frozenset({1}), frozenset({2})


def annotated_note(
    row_id: int, subject_id: int, text: str, labels: dict[str, str]
) -> AnnotatedNote:
    """Najde pozice vymyšlených slov nezávisle na klasifikátoru.

    Returns:
        Zpráva se značkami na pozicích slov.
    """
    return AnnotatedNote(
        row_id,
        subject_id,
        text,
        {
            MentionSpan(text.index(word), text.index(word) + len(word)): NegationLabel(
                label
            )
            for word, label in labels.items()
        },
    )


def evaluate(
    memory: EvaluationMemory,
    part: EvaluationPart,
    partitioner: PatientPartitioner,
    seed: int = 0,
) -> None:
    """Spustí use case se skutečnými pravidly a metrikami."""
    AssertionEvaluationRun(
        part=part,
        seed=seed,
        config=FixedArtifact(),
        rules=LoadedFile(ASSERTION_RULES_PATH, load_assertion_rules),
        corpus=memory,
        partitioner=partitioner,
        scorer=SklearnScorer(),
        environment=memory,
        sink=memory,
        mentions=FixedArtifact(),
        manifest=ManifestCapture(memory),
    ).run()


@pytest.mark.parametrize("part", list(EvaluationPart))
def test_matrix_and_metrics(part: EvaluationPart) -> None:
    """Matice a metriky odpovídají ručně spočteným TP, FP, FN a TN."""
    memory = EvaluationMemory((
        annotated_note(
            11,
            1,
            "no fever, denies chest pain. diabetes. possible pneumonia",
            {
                "fever": "yes",
                "chest pain": "yes",
                "diabetes": "no",
                "pneumonia": "unsure",
            },
        ),
        annotated_note(
            12, 1, "hepatitis. No cough", {"hepatitis": "yes", "cough": "no"}
        ),
        annotated_note(21, 2, "no rash", {"rash": "yes"}),
    ))
    evaluate(memory, part, FixedPartitions())
    manifest = memory.manifest
    assert manifest is not None
    expected = {label: dict.fromkeys(AssertionStatus, 0) for label in NegationLabel}
    if part is EvaluationPart.DEVELOPMENT:
        expected[NegationLabel.YES].update({
            AssertionStatus.NEGATED: 2,
            AssertionStatus.AFFIRMED: 1,
        })
        expected[NegationLabel.NO].update({
            AssertionStatus.NEGATED: 1,
            AssertionStatus.AFFIRMED: 1,
        })
        expected[NegationLabel.UNSURE].update({AssertionStatus.UNCERTAIN: 1})
        assert manifest.notes == 2
        assert manifest.negation == DecisionMetrics(2 / 3, 2 / 3, 2 / 3, 3 / 5)
    else:
        expected[NegationLabel.YES][AssertionStatus.NEGATED] = 1
        assert manifest.notes == 1
        assert manifest.negation.f1 == 1
    assert manifest.patients == 1
    assert manifest.counts == expected


@pytest.mark.parametrize(
    ("labels", "expected"),
    [
        ({"yes"}, "yes"),
        ({"no"}, "no"),
        ({"yes", "no"}, "unsure"),
        ({"no", "unsure"}, "unsure"),
    ],
)
def test_merged_label(labels: set[str], expected: str) -> None:
    """Shoda a rozpor se slučují podle rozhodnutí protokolu."""
    assert merged_label([NegationLabel(label) for label in labels]) is NegationLabel(
        expected
    )


@pytest.mark.parametrize("seed", range(10))
def test_parts_balance_negations(seed: int) -> None:
    """Ladicí část obsahuje právě jednoho ze dvou pacientů s negacemi."""
    text = " ".join(f"symptom{index}" for index in range(10))
    memory = EvaluationMemory(
        tuple(
            annotated_note(
                patient,
                patient,
                text,
                dict.fromkeys(text.split(), "yes" if patient <= 2 else "no"),
            )
            for patient in range(1, 5)
        )
    )
    evaluate(memory, EvaluationPart.DEVELOPMENT, StratifiedGroupFolds(), seed)
    assert len({mention.subject_id for mention in memory.mentions} & {1, 2}) == 1
