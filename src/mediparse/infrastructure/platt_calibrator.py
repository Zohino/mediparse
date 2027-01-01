"""Plattovo škálování přes veřejné API logistické regrese sklearn."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from sklearn.linear_model import LogisticRegression

from mediparse.domain.calibration import PlattScaling
from mediparse.domain.inputs import InvalidInputError
from mediparse.infrastructure.sklearn_families import fit_converged

if TYPE_CHECKING:
    from collections.abc import Sequence


@dataclass(frozen=True)
class LogisticPlattCalibrator:
    """Odhad dvou parametrů s vyhlazenými Plattovými cíli."""

    @staticmethod
    def fit(scores: Sequence[float], truth: Sequence[bool]) -> PlattScaling:
        """Naučí převod jen ze skóre a pravdy validační části.

        Returns:
            Parametry logistického převodu.

        Raises:
            InvalidInputError: Řešič nedosáhl konvergence.
        """
        positives = sum(truth)
        negatives = len(truth) - positives
        targets = np.where(
            truth, (positives + 1) / (positives + 2), 1 / (negatives + 2)
        )
        model = LogisticRegression(
            C=np.inf, solver="newton-cholesky", tol=1e-8, max_iter=1000
        )
        # Dvě opačné třídy s vahami cíle a doplňku dávají měkký Plattův cíl
        # přes veřejné API, které jinak přijímá pouze diskrétní labely.
        matrix = np.tile(np.asarray(scores, dtype=float), 2).reshape(-1, 1)
        labels = np.repeat([1, 0], len(scores))
        weights = np.concatenate((targets, 1 - targets))
        if not fit_converged(lambda: model.fit(matrix, labels, sample_weight=weights)):
            msg = "Plattovo škálování nedosáhlo konvergence."
            raise InvalidInputError(msg)
        return PlattScaling(float(model.coef_[0, 0]), float(model.intercept_[0]))
