"""Agregovaná kvalita modelů a párových rozdílů po pacientech."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from itertools import combinations
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict

from mediparse.domain.bootstrap import BootstrapPlan
from mediparse.domain.digest import Sha256
from mediparse.domain.environment import Environment
from mediparse.domain.identity import RowId

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from mediparse.domain.bootstrap import Interval
    from mediparse.domain.diagnosis import Diagnosis
    from mediparse.domain.identity import Fold


class QualityMetric(StrEnum):
    """Metriky kvality a počty odlišných rozhodnutí vůči ICD na zprávu."""

    F1 = "f1"
    MACRO_F1 = "macro_f1"
    MICRO_F1 = "micro_f1"
    FALSE_NEGATIVES = "false_negatives_per_note"
    FALSE_POSITIVES = "false_positives_per_note"
    MISMATCHES = "mismatches_per_note"


@dataclass(frozen=True)
class ConfusionCounts:
    """Počty správných nálezů a obou druhů chybných rozhodnutí."""

    true_positives: int
    false_positives: int
    false_negatives: int


@dataclass(frozen=True)
class PatientOutcome:
    """Součty rozhodnutí pacienta a počet jeho zpráv v jednom foldu."""

    fold: Fold
    notes: int
    counts: Mapping[Diagnosis, ConfusionCounts]


@dataclass(frozen=True)
class QualityEstimate:
    """Bodový odhad, interval a rozsah hodnot foldů."""

    metric: QualityMetric
    diagnosis: Diagnosis | None
    estimate: float
    interval: Interval
    fold_min: float
    fold_max: float


@dataclass(frozen=True)
class QualityEstimates:
    """Odhady v pořadí vstupních řádků a jejich dvojic."""

    rows: tuple[tuple[QualityEstimate, ...], ...]
    differences: tuple[tuple[QualityEstimate, ...], ...]


@dataclass(frozen=True)
class QualityRecord:
    """Veřejný agregát metriky s původem evaluace daného řádku."""

    row_id: RowId
    baseline_row_id: RowId | None
    metric: QualityMetric
    diagnosis: Diagnosis | None
    estimate: float
    low: float
    high: float
    fold_min: float
    fold_max: float
    evaluation_manifest_sha256: str
    metrics_sha256: str
    dataset_sha256: str
    split_sha256: str


class QualityManifest(BaseModel):
    """Původ tabulky kvality a plán jejího převzorkování."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    bootstrap: BootstrapPlan
    bootstrap_sha256: Sha256
    dataset_sha256: Sha256
    split_sha256: Sha256
    evaluation_manifests: dict[RowId, Sha256]
    quality_sha256: Sha256
    environment: Environment


def compared_pairs(row_ids: Sequence[RowId]) -> tuple[tuple[RowId, RowId], ...]:
    """Určí všechny dvojice: základna a pozdější řádek v pořadí matice.

    Returns:
        Dvojice určující směr rozdílu pozdější minus základna.
    """
    return tuple(combinations(row_ids, 2))
