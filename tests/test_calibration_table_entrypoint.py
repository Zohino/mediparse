"""Ruční kontrola přiřazení kalibrátorů k názvům metod."""

from mediparse.domain.calibration import CalibrationMethod
from mediparse.entrypoints.calibration_table import CALIBRATORS


def test_calibrator_names_match_manual_pooling() -> None:
    """Izotonická regrese sloučí skóre dva a tři na jednu polovinu."""
    probabilities = {
        method: calibrator.fit(
            [1, 2, 3, 4, 5, 6], [False, True, False, True, True, True]
        ).probabilities([2])
        for method, calibrator in CALIBRATORS.items()
    }
    assert probabilities[CalibrationMethod.ISOTONIC] == [0.5]
    assert probabilities[CalibrationMethod.PLATT] != [0.5]
