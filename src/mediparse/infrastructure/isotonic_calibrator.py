"""Izotonický převod přes veřejné API scikit-learn."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from sklearn.isotonic import IsotonicRegression

if TYPE_CHECKING:
    from collections.abc import Sequence


@dataclass(frozen=True)
class IsotonicProbabilityMap:
    """Naučená neklesající interpolace pravděpodobností."""

    model: IsotonicRegression

    def probabilities(self, scores: Sequence[float]) -> list[float]:
        """Převede skóre s krajními hodnotami mimo učicí rozsah.

        Returns:
            Pravděpodobnosti pozitivní třídy.
        """
        # Interpolace může zaokrouhlením přesáhnout 1 (stejně řeší sklearn/calibration.py),
        # což by v reliability_bins vytvořilo neexistující pásmo 15.
        return np.minimum(self.model.predict(scores), 1).tolist()


@dataclass(frozen=True)
class IsotonicCalibrator:
    """Odhad neklesajícího převodu na validační části."""

    @staticmethod
    def fit(scores: Sequence[float], truth: Sequence[bool]) -> IsotonicProbabilityMap:
        """Naučí knihovní izotonickou regresi.

        Returns:
            Převod s oříznutím mimo rozsah validačních skóre.
        """
        return IsotonicProbabilityMap(
            IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(
                scores, truth
            )
        )
