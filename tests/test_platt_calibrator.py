"""Nezávislé podmínky maxima věrohodnosti Plattova převodu."""

from unittest.mock import Mock

import pytest

from mediparse.domain.inputs import InvalidInputError
from mediparse.infrastructure.platt_calibrator import LogisticPlattCalibrator


def test_platt_likelihood_matches_manual_targets() -> None:
    """Vyhlazené cíle 1/5 a 3/4 dávají ručně spočítané součty."""
    scores = [-1, -0.8, -0.5, 0.4, 0.9]
    scaling = LogisticPlattCalibrator().fit(scores, [False, False, False, True, True])
    probabilities = [scaling.probability(score) for score in scores]
    assert sum(probabilities) == pytest.approx(2.1)
    assert sum(
        score * p for score, p in zip(scores, probabilities, strict=True)
    ) == pytest.approx(0.515)
    assert scaling.slope == pytest.approx(1.63037, abs=1e-4)
    assert scaling.intercept == pytest.approx(-0.06073, abs=1e-4)


def test_nonconverged_fit_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """Nekonvergující řešič nesmí vrátit parametry převodu."""
    monkeypatch.setattr(
        "mediparse.infrastructure.platt_calibrator.fit_converged",
        Mock(return_value=False),
    )
    with pytest.raises(InvalidInputError, match="nedosáhlo konvergence"):
        LogisticPlattCalibrator().fit([-1.0, 1.0], [False, True])
