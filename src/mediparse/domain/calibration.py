"""Pravděpodobnosti a kalibrace pozitivní třídy ve společných pásmech."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, exp
from typing import TYPE_CHECKING, Final

from pydantic import BaseModel, ConfigDict

from mediparse.domain.digest import Sha256
from mediparse.domain.environment import Environment
from mediparse.domain.identity import RowId

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mediparse.domain.diagnosis import Diagnosis

BINS: Final = 15


@dataclass(frozen=True)
class PlattScaling:
    """Logistický převod skóre naučený na validaci."""

    slope: float
    intercept: float

    def probability(self, score: float) -> float:
        """Převede skóre stabilně i pro krajní hodnoty.

        Returns:
            Pravděpodobnost pozitivní třídy.
        """
        value = self.slope * score + self.intercept
        if value >= 0:
            return 1 / (1 + exp(-value))
        exponential = exp(value)
        return exponential / (1 + exponential)


@dataclass(frozen=True)
class ReliabilityBin:
    """Součty zpráv jednoho zprava uzavřeného pásma."""

    index: int
    notes: int
    positives: int
    probability_sum: float

    @property
    def observed_share(self) -> float:
        """Skutečný podíl pozitivních zpráv."""
        return self.positives / self.notes

    @property
    def mean_probability(self) -> float:
        """Průměrná předpovězená pravděpodobnost."""
        return self.probability_sum / self.notes


def reliability_bins(
    truth: Sequence[bool], probabilities: Sequence[float]
) -> tuple[ReliabilityBin, ...]:
    """Sečte zprávy v neprázdných pásmech vzestupně podle indexu.

    Returns:
        Pásma ((m-1)/15, m/15], s nulou v prvním pásmu.
    """
    return merged_bins((
        tuple(
            ReliabilityBin(
                max(ceil(probability * BINS) - 1, 0), 1, int(actual), probability
            )
            for actual, probability in zip(truth, probabilities, strict=True)
        ),
    ))


def merged_bins(
    folds: Sequence[Sequence[ReliabilityBin]],
) -> tuple[ReliabilityBin, ...]:
    """Sloučí součty stejných pásem přes foldy.

    Returns:
        Neprázdná pásma ve vzestupném pořadí.
    """
    groups: dict[int, ReliabilityBin] = {}
    for fold in folds:
        for item in fold:
            previous = groups.get(item.index, ReliabilityBin(item.index, 0, 0, 0.0))
            groups[item.index] = ReliabilityBin(
                item.index,
                previous.notes + item.notes,
                previous.positives + item.positives,
                previous.probability_sum + item.probability_sum,
            )
    return tuple(groups[index] for index in sorted(groups))


def expected_calibration_error(bins: Sequence[ReliabilityBin]) -> float:
    """Spočítá váženou absolutní chybu podílu pozitivních.

    Returns:
        ECE přes všechny zprávy pásem.
    """
    return sum(abs(item.positives - item.probability_sum) for item in bins) / sum(
        item.notes for item in bins
    )


def brier_score(truth: Sequence[bool], probabilities: Sequence[float]) -> float:
    """Spočítá průměrnou kvadratickou chybu pravděpodobnosti.

    Returns:
        Brierovo skóre pozitivní třídy.
    """
    return sum(
        (probability - actual) ** 2
        for actual, probability in zip(truth, probabilities, strict=True)
    ) / len(truth)


@dataclass(frozen=True)
class CalibrationRecord:
    """Souhrn kalibrace diagnózy po foldech s původem evaluace."""

    row_id: RowId
    diagnosis: Diagnosis
    brier_mean: float
    brier_sd: float
    ece_mean: float
    ece_sd: float
    evaluation_manifest_sha256: str
    metrics_sha256: str
    dataset_sha256: str
    split_sha256: str


@dataclass(frozen=True)
class CalibrationBinRecord:
    """Veřejné pásmo sloučených pravděpodobností se spočítanými podíly."""

    row_id: RowId
    diagnosis: Diagnosis
    bin: int
    notes: int
    positives: int
    mean_probability: float
    observed_share: float
    evaluation_manifest_sha256: str
    metrics_sha256: str
    dataset_sha256: str
    split_sha256: str


class CalibrationManifest(BaseModel):
    """Původ veřejných agregátů a počet společných pásem."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    bins: int
    dataset_sha256: Sha256
    split_sha256: Sha256
    evaluation_manifests: dict[RowId, Sha256]
    validation_manifests: dict[RowId, tuple[Sha256, ...]]
    calibration_sha256: Sha256
    bins_sha256: Sha256
    environment: Environment
