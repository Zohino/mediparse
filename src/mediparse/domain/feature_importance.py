"""Vliv příznaků na skóre a jejich společné pořadí přes foldy."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import mean
from typing import TYPE_CHECKING, Final

from pydantic import BaseModel, ConfigDict, PositiveInt

from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.digest import Sha256
from mediparse.domain.environment import Environment
from mediparse.domain.identity import RowId
from mediparse.domain.inputs import InvalidInputError

if TYPE_CHECKING:
    from collections.abc import Sequence

TOP_FEATURES: Final = 15
CANDIDATE_FEATURES: Final = 1000


@dataclass(frozen=True)
class FeatureInfluence:
    """Průměrný absolutní příspěvek příznaku v jednom foldu."""

    diagnosis: Diagnosis
    feature: str
    influence: float
    weight: float
    notes: int


@dataclass(frozen=True)
class FoldFeatures:
    """Kandidáti všech diagnóz a velikost odloženého foldu."""

    notes: int
    features: tuple[FeatureInfluence, ...]


@dataclass(frozen=True)
class RankedFeature:
    """Pořadí a rozsah vlivu příznaku přes foldy."""

    diagnosis: Diagnosis
    rank: int
    feature: str
    influence: float
    influence_min: float
    influence_max: float
    weight: float
    weight_min: float
    weight_max: float
    notes: int
    evaluated_notes: int


@dataclass(frozen=True)
class FeatureImportanceRecord:
    """Veřejný příznak s původem evaluace."""

    row_id: RowId
    ranked: RankedFeature
    evaluation_manifest_sha256: str
    metrics_sha256: str
    dataset_sha256: str
    split_sha256: str


class FeatureImportanceManifest(BaseModel):
    """Původ tabulky vlivu a modely v pořadí foldů."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    row_id: RowId
    top_features: PositiveInt
    candidate_features: PositiveInt
    evaluation_manifest_sha256: Sha256
    dataset_sha256: Sha256
    split_sha256: Sha256
    lemmas_sha256: Sha256 | None
    model_files_sha256: tuple[Sha256, ...]
    importance_sha256: Sha256
    environment: Environment


def rank_features(
    folds: Sequence[FoldFeatures], limit: int
) -> tuple[RankedFeature, ...]:
    """Seřadí společné příznaky podle průměrného vlivu.

    Returns:
        Nejvýše limit příznaků každé diagnózy v pořadí diagnóz.

    Raises:
        InvalidInputError: Diagnóza nemá společného kandidáta.
    """
    indexed = []
    for fold in folds:
        by_feature = {(item.diagnosis, item.feature): item for item in fold.features}
        indexed.append(by_feature)
    common = set.intersection(*(set(items) for items in indexed)) if indexed else set()
    result = []
    for diagnosis in Diagnosis:
        features = [key for key in common if key[0] == diagnosis]
        if not features:
            msg = f"Diagnóza {diagnosis.value} nemá příznak společný všem foldům."
            raise InvalidInputError(msg)
        features.sort(
            key=lambda key: (-mean(items[key].influence for items in indexed), key[1])
        )
        for rank, key in enumerate(features[:limit], 1):
            values = [items[key] for items in indexed]
            influences = [item.influence for item in values]
            weights = [item.weight for item in values]
            result.append(
                RankedFeature(
                    diagnosis,
                    rank,
                    key[1],
                    mean(influences),
                    min(influences),
                    max(influences),
                    mean(weights),
                    min(weights),
                    max(weights),
                    sum(item.notes for item in values),
                    sum(fold.notes for fold in folds),
                )
            )
    return tuple(result)
