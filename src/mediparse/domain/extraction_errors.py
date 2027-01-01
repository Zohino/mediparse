"""Příčiny nesouladu extrakce po vrstvách a veřejné součty."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, NamedTuple

from pydantic import BaseModel, ConfigDict

from mediparse.domain.assertion import AssertionStatus
from mediparse.domain.digest import Sha256
from mediparse.domain.environment import Environment
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.note_slots import COUNTED_STATUSES, RULES_METHOD
from mediparse.domain.outcome import Outcome, outcome_of

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from collections.abc import Set as AbstractSet

    from mediparse.domain.extraction_entity import Entity


class ErrorLayer(StrEnum):
    """Vrstva, ve které zmínka ztratila platnost."""

    ENTITY = "entity"
    ASSERTION = "assertion"
    SLOT = "slot"


class Cause(StrEnum):
    """Jediná příčina přehlédnutí nebo podezření u nálezu."""

    MODEL_MISSED = "model_missed"
    NO_TERM = "no_term"
    NEGATED = "negated"
    FAMILY_HISTORY = "family_history"
    HYPOTHETICAL = "hypothetical"
    UNCERTAIN = "uncertain"
    CONTRADICTED = "contradicted"
    OTHER_CATEGORY = "other_category"
    UNEXPLAINED = "unexplained"

    @property
    def layer(self) -> ErrorLayer | None:
        """Vrátí vrstvu příčiny nebo chybějící signál.

        Returns:
            Vrstva odpovídající významu příčiny.
        """
        if self in {Cause.MODEL_MISSED, Cause.NO_TERM}:
            return ErrorLayer.ENTITY
        if self is Cause.OTHER_CATEGORY:
            return ErrorLayer.SLOT
        if self is Cause.UNEXPLAINED:
            return None
        return ErrorLayer.ASSERTION


class PairEvidence(NamedTuple):
    """Agregát dvojic se stejnými nálezy a nejsilnějšími doklady."""

    category: str
    entity: Entity
    found: frozenset[str]
    affirmed: frozenset[str]
    coded: bool
    strongest: AssertionStatus | None
    here: AssertionStatus | None
    counted_elsewhere: bool
    negated: bool
    pairs: int

    @property
    def counted_here(self) -> bool:
        """Určí, zda pravidla v kategorii mají počítaný doklad.

        Returns:
            Přítomnost tvrzené nebo nejisté zmínky.
        """
        return self.here in COUNTED_STATUSES


def cause_of(pair: PairEvidence, method: str) -> Cause:
    """Vybere první platnou příčinu podle síly dokladů.

    Returns:
        Příčina přehlédnutí nebo podezření u nalezené dvojice.
    """
    if method in pair.found:
        if method not in pair.affirmed:
            return Cause.UNCERTAIN
        if pair.negated:
            return Cause.CONTRADICTED
        return Cause.OTHER_CATEGORY if pair.counted_elsewhere else Cause.UNEXPLAINED
    if pair.counted_here:
        return Cause.MODEL_MISSED
    if pair.counted_elsewhere:
        return Cause.OTHER_CATEGORY
    return Cause(pair.strongest) if pair.strongest is not None else Cause.NO_TERM


@dataclass(frozen=True)
class ErrorCount:
    """Počet dvojic stejné entity, výsledku a příčiny."""

    method: str
    category: str
    entity: Entity
    selected: bool
    outcome: Outcome
    cause: Cause
    pairs: int


@dataclass(frozen=True)
class ExpressionCount:
    """Dvojice nesené výrazem a dvojice nesené pouze tímto výrazem."""

    category: str
    entity: Entity
    expression: str
    selected: bool
    pairs: int
    coded: int
    sole_pairs: int
    sole_coded: int


@dataclass(frozen=True)
class CueCount:
    """Netvrzené dvojice signálu proti tvrzeným dvojicím téže entity."""

    category: str
    entity: Entity
    status: AssertionStatus
    cue: str
    selected: bool
    pairs: int
    coded: int
    affirmed_pairs: int
    affirmed_coded: int


def error_counts(
    pairs: Iterable[PairEvidence], methods: Sequence[str], selected: AbstractSet[Entity]
) -> list[ErrorCount]:
    """Ověří soulad nového průchodu a rozloží nenulové výsledky cest.

    Returns:
        Seřazené veřejné součty bez správně nenalezených dvojic.

    Raises:
        InvalidInputError: Doklady a hotová extrakce pravidel se liší.
    """
    counts: Counter[tuple[str, str, Entity, Outcome, Cause]] = Counter()
    for pair in pairs:
        if (
            pair.counted_here != (RULES_METHOD in pair.found)
            or (pair.here is AssertionStatus.AFFIRMED)
            != (RULES_METHOD in pair.affirmed)
            or any(
                found and RULES_METHOD not in found
                for found in (pair.found, pair.affirmed)
            )
        ):
            msg = "Zmínky neodpovídají nálezům pravidel."
            raise InvalidInputError(msg)
        for method in methods:
            if method not in pair.found and not pair.coded:
                continue
            counts[
                method,
                pair.category,
                pair.entity,
                outcome_of(coded=pair.coded, predicted=method in pair.found),
                cause_of(pair, method),
            ] += pair.pairs
    return [
        ErrorCount(method, category, entity, entity in selected, outcome, cause, count)
        for (method, category, entity, outcome, cause), count in sorted(counts.items())
        if count
    ]


class ExtractionErrorsManifest(BaseModel):
    """Otisky dokladů, veřejných součtů a všech vstupů rozboru."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    errors_sha256: Sha256
    expressions_sha256: Sha256
    cues_sha256: Sha256
    evidence_sha256: Sha256
    slots_sha256: dict[str, Sha256]
    reference_sha256: Sha256
    cohort_sha256: Sha256
    configs_sha256: dict[str, Sha256]
    notes: int
    environment: Environment
