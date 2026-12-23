"""Anotované zmínky a agregáty měření asertace."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Annotated

from pydantic import BaseModel, ConfigDict, Field

from mediparse.domain.assertion import AssertionStatus
from mediparse.domain.bootstrap import BootstrapPlan, Interval
from mediparse.domain.digest import Sha256
from mediparse.domain.environment import Environment
from mediparse.domain.evaluation import DecisionMetrics
from mediparse.domain.seed import Seed

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping

    from mediparse.domain.identity import SubjectId
    from mediparse.domain.mention_span import MentionSpan

ExtNoteId = Annotated[int, Field(gt=0)]


class NegationLabel(StrEnum):
    """Klinická anotace negace."""

    YES = "yes"
    NO = "no"
    UNSURE = "unsure"


class EvaluationPart(StrEnum):
    """Oddělené části pro ladění a konečné měření."""

    DEVELOPMENT = "development"
    TEST = "test"


@dataclass(frozen=True)
class AnnotatedNote:
    """Zpráva s jednou značkou pro každé anotované místo."""

    note_row_id: ExtNoteId
    subject_id: SubjectId
    text: str
    labels: Mapping[MentionSpan, NegationLabel]


@dataclass(frozen=True)
class AnnotatedCorpus:
    """Anotované zprávy a otisky jejich zdrojů."""

    notes: tuple[AnnotatedNote, ...]
    sources: Mapping[str, Sha256]


@dataclass(frozen=True)
class AssessedMention:
    """Anotace a určený stav místa bez textu zprávy."""

    note_row_id: ExtNoteId
    subject_id: SubjectId
    span: MentionSpan
    label: NegationLabel
    baseline: AssertionStatus
    status: AssertionStatus


def merged_label(labels: Collection[NegationLabel]) -> NegationLabel:
    """Sloučí stejné značky, rozpor označí jako nejistý.

    Returns:
        Jediná různá značka, jinak UNSURE.
    """
    distinct = set(labels)
    return distinct.pop() if len(distinct) == 1 else NegationLabel.UNSURE


@dataclass(frozen=True)
class F1Intervals:
    """Párové intervaly obou F1 a rozdílu laděné proti výchozí verzi."""

    baseline: Interval
    tuned: Interval
    difference: Interval


class NegationResult(BaseModel):
    """Matice a metriky jedné verze pravidel popření."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    counts: dict[NegationLabel, dict[AssertionStatus, int]]
    metrics: DecisionMetrics


class AssertionEvaluationManifest(BaseModel):
    """Veřejné agregáty a provenance měření asertace."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    part: EvaluationPart
    seed: Seed
    sources: dict[str, Sha256]
    config_sha256: Sha256
    rules_sha256: Sha256
    mentions_sha256: Sha256
    environment: Environment
    notes: int
    patients: int
    baseline: NegationResult
    tuned: NegationResult
    bootstrap: BootstrapPlan
    f1_intervals: F1Intervals
