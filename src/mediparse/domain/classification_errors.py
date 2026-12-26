"""Výsledky klasifikace a nejsilnější doklad diagnózy v textu."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from functools import cached_property
from typing import TYPE_CHECKING, NamedTuple

from pydantic import BaseModel, ConfigDict

from mediparse.domain.assertion import (
    AssertionClassifier,
    AssertionStatus,
    ensure_family_sections,
)
from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.digest import Sha256
from mediparse.domain.environment import Environment
from mediparse.domain.extraction_scope import EntityClass
from mediparse.domain.identity import RowId
from mediparse.domain.note_sections import section_spans

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mediparse.domain.assertion import AssertionRules
    from mediparse.domain.gazetteer import Gazetteer
    from mediparse.domain.mention_span import MentionSpan
    from mediparse.domain.section_headers import SectionLexicon


class Outcome(StrEnum):
    """Čtyři výsledky binární klasifikace vůči kódu."""

    TRUE_POSITIVE = "tp"
    FALSE_POSITIVE = "fp"
    FALSE_NEGATIVE = "fn"
    TRUE_NEGATIVE = "tn"


def outcome_of(*, coded: bool, predicted: bool) -> Outcome:
    """Vrátí výsledek klasifikace vůči kódu.

    Returns:
        Buňka matice záměn.
    """
    if coded:
        return Outcome.TRUE_POSITIVE if predicted else Outcome.FALSE_NEGATIVE
    return Outcome.FALSE_POSITIVE if predicted else Outcome.TRUE_NEGATIVE


class StrongestMention(NamedTuple):
    """Stav a pozice nejsilnější zmínky diagnózy."""

    status: AssertionStatus
    start: int


@dataclass(frozen=True, kw_only=True)
class DiagnosisMentions:
    """Výběr nejsilnější zmínky z celé zprávy."""

    gazetteer: Gazetteer
    lexicon: SectionLexicon
    assertion: AssertionRules

    def __post_init__(self) -> None:
        """Ověří rodinné oddíly proti lexikonu."""
        ensure_family_sections(self.assertion, self.lexicon)

    @cached_property
    def _classifier(self) -> AssertionClassifier:
        return AssertionClassifier(self.assertion)

    def strongest(
        self, note_id: str, text: str, mentions: Sequence[MentionSpan]
    ) -> dict[Diagnosis, StrongestMention]:
        """Vybere stav podle priority, při rovnosti první výskyt.

        Returns:
            Diagnózy pětice, které slovník našel.
        """
        statuses = self._classifier.statuses(
            text, mentions, section_spans(note_id, text, self.lexicon)
        )
        strongest = {}
        # Později deklarovaný stav je silnější doklad; jeho změna ovlivní horní mez přesnosti.
        priority = tuple(AssertionStatus)
        for mention, status in zip(mentions, statuses, strict=True):
            for entity in self.gazetteer.entities_of(text[mention.start : mention.end]):
                if (
                    entity.entity_class != EntityClass.DIAGNOSES
                    or entity.key not in Diagnosis
                ):
                    continue
                diagnosis = Diagnosis(entity.key)
                candidate = StrongestMention(status, mention.start)
                strongest[diagnosis] = max(
                    candidate,
                    strongest.get(diagnosis, candidate),
                    key=lambda item: (priority.index(item.status), -item.start),
                )
        return strongest


@dataclass(frozen=True)
class MentionCount:
    """Počet zpráv podle výsledku a nejsilnější zmínky."""

    row_id: RowId
    diagnosis: Diagnosis
    outcome: Outcome
    mention: AssertionStatus | None
    notes: int
    evaluation_manifest_sha256: str
    metrics_sha256: str
    dataset_sha256: str
    split_sha256: str


@dataclass(frozen=True)
class VariantCount:
    """Počet zpráv s variantou názvu podle výsledku."""

    row_id: RowId
    diagnosis: Diagnosis
    variant: str
    outcome: Outcome
    notes: int
    evaluation_manifest_sha256: str
    metrics_sha256: str
    dataset_sha256: str
    split_sha256: str


@dataclass(frozen=True)
class Misclassification:
    """Soukromý odkaz na chybu bez textu zprávy."""

    row_id: RowId
    fold: int
    note_id: str
    diagnosis: Diagnosis
    outcome: Outcome
    mention: StrongestMention | None
    score: float


class ErrorAnalysisManifest(BaseModel):
    """Otisky vstupů a všech výstupů rozboru chyb."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    dataset_sha256: Sha256
    split_sha256: Sha256
    configs_sha256: dict[str, Sha256]
    evaluation_manifests: dict[RowId, Sha256]
    mentions_sha256: Sha256
    variants_sha256: Sha256
    examples_sha256: Sha256
    environment: Environment
