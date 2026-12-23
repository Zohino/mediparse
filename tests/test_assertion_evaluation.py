"""Měření asertace proti ručnímu orákulu nad vymyšlenými zprávami."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from operator import itemgetter
from typing import TYPE_CHECKING, override

import pyarrow.parquet as pq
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
from mediparse.domain.bootstrap import BootstrapPlan
from mediparse.domain.environment import Environment
from mediparse.domain.evaluation import DecisionMetrics
from mediparse.domain.mention_span import MentionSpan
from mediparse.entrypoints.assertion_evaluation import AssertionEvaluationPaths, run
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.infrastructure.assertion_rules_file import load_assertion_rules
from mediparse.infrastructure.assessed_mentions_table import SCHEMA
from mediparse.infrastructure.file_digest import LoadedFile
from mediparse.infrastructure.patient_bootstrap import PatientF1Bootstrap
from mediparse.infrastructure.sklearn_metrics import SklearnScorer
from mediparse.infrastructure.sklearn_split import StratifiedGroupFolds
from tests.assertion_support import write_ext_notes
from tests.support import (
    REPOSITORY_ASSERTION_RULES,
    FixedArtifact,
    fixed_revision,
    mark_synthetic,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path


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
        rules=LoadedFile(REPOSITORY_ASSERTION_RULES, load_assertion_rules),
        corpus=memory,
        partitioner=partitioner,
        scorer=SklearnScorer(),
        bootstrap=PatientF1Bootstrap(),
        plan=BootstrapPlan(resamples=2000, confidence=0.95, seed=0),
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
            12,
            1,
            "hepatitis. No cough. Did not respond well to nausea",
            {"hepatitis": "yes", "cough": "no", "nausea": "no"},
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
            AssertionStatus.AFFIRMED: 2,
        })
        expected[NegationLabel.UNSURE].update({AssertionStatus.UNCERTAIN: 1})
        assert manifest.notes == 2
        assert manifest.tuned.metrics == DecisionMetrics(2 / 3, 2 / 3, 2 / 3, 2 / 3)
        assert manifest.baseline.metrics == DecisionMetrics(1 / 2, 2 / 3, 4 / 7, 1 / 2)
        baseline_f1, tuned_f1, difference = 4 / 7, 2 / 3, 2 / 21
    else:
        expected[NegationLabel.YES][AssertionStatus.NEGATED] = 1
        assert manifest.notes == 1
        assert manifest.baseline.metrics.f1 == manifest.tuned.metrics.f1 == 1
        baseline_f1, tuned_f1, difference = 1, 1, 0
    assert manifest.patients == 1
    assert manifest.tuned.counts == expected
    if part is EvaluationPart.DEVELOPMENT:
        expected[NegationLabel.NO].update({
            AssertionStatus.NEGATED: 2,
            AssertionStatus.AFFIRMED: 1,
        })
    assert manifest.baseline.counts == expected
    for interval, value in (
        (manifest.f1_intervals.baseline, baseline_f1),
        (manifest.f1_intervals.candidate, tuned_f1),
        (manifest.f1_intervals.difference, difference),
    ):
        assert (interval.low, interval.high) == pytest.approx((value, value))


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


def test_parts_are_disjoint_by_patient(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Obě části pokryjí všechna místa bez průniku pacientů a bez úniku do agregátu."""
    caplog.set_level(logging.INFO)
    mark_synthetic(tmp_path)
    notes = []
    labels = []
    expected = set()
    private_values = {"zebrafever"}
    for patient in range(20):
        subject_id = 90000117 + patient
        for number in range(2 if patient % 2 else 1):
            row_id = 90000017 + 2 * patient + number
            private_values.update((str(row_id), str(subject_id)))
            text = "no zebrafever. cough. Did not respond well to nausea"
            notes.append({"row_id": row_id, "subject_id": subject_id, "text": text})
            for word, label in (
                ("zebrafever", "yes"),
                ("cough", "no"),
                ("nausea", "no"),
            ):
                span = MentionSpan(text.index(word), text.index(word) + len(word))
                labels.append({
                    "row_id": row_id,
                    "trigger_word": word,
                    "start": span.start,
                    "end": span.end,
                    "detection": "yes",
                    "negation": label,
                })
                expected.add((row_id, subject_id, *span, label))
    labels.reverse()
    write_ext_notes(tmp_path, notes, labels)
    patients = []
    actual = set()
    for part in EvaluationPart:
        paths = AssertionEvaluationPaths(
            notes=tmp_path / "notes.csv",
            labels=tmp_path / "labels.csv",
            rules=REPOSITORY_ASSERTION_RULES,
            config=tmp_path / "ext_notes.json",
            mentions=tmp_path / f"{part}.parquet",
            manifest=tmp_path / f"{part}.json",
        )
        assert (
            run(
                paths=paths,
                part=part.value,
                environ={"CODEX_THREAD_ID": "test"},
                revision=fixed_revision,
            )
            is ExitCode.OK
        )
        table = pq.read_table(paths.mentions)
        assert table.schema.equals(SCHEMA)
        rows = table.to_pylist()
        for row in rows:
            if row["start"] == text.index("nausea"):
                assert row["baseline_status"] == "negated"
                assert row["status"] == "affirmed"
        assert rows == sorted(rows, key=itemgetter("row_id", "start", "end"))
        patients.append({row["subject_id"] for row in rows})
        actual.update(
            (row["row_id"], row["subject_id"], row["start"], row["end"], row["label"])
            for row in rows
        )
        content = paths.manifest.read_text(encoding="utf-8")
        manifest = AssertionEvaluationManifest.model_validate_json(content)
        assert (
            manifest.mentions_sha256
            == hashlib.sha256(paths.mentions.read_bytes()).hexdigest()
        )
        assert set(manifest.environment.packages) == {
            "python",
            "pydantic",
            "pyarrow",
            "scikit-learn",
            "numpy",
        }
        for private in private_values:
            assert private not in content
            assert private not in caplog.text
    assert patients[0].isdisjoint(patients[1])
    assert actual == expected
