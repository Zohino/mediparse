"""Ruční orákula pravděpodobností a pásem kalibrace."""

from unittest.mock import Mock

import pytest
from hypothesis import given
from hypothesis import strategies as st

from mediparse.domain.calibration import (
    CalibrationMethod,
    PlattScaling,
    brier_score,
    cross_fitted_brier,
    expected_calibration_error,
    merged_bins,
    primary_method,
    reliability_bins,
)


def test_right_closed_bins_and_manual_errors() -> None:
    """Hranice i obě chyby odpovídají definici z briefu."""
    assert [
        item.index for item in reliability_bins([False] * 5, [0, 0.1, 0.2, 0.9, 1])
    ] == [0, 1, 2, 13, 14]
    probabilities = [0.1, 0.1, 0.9, 0.9]
    truth = [False, True, True, True]
    assert brier_score(truth, probabilities) == pytest.approx(0.21)
    assert expected_calibration_error(
        reliability_bins(truth, probabilities)
    ) == pytest.approx(0.25)
    assert PlattScaling(1, 0).probability(1000) == 1
    assert PlattScaling(1, 0).probability(-1000) == 0


@given(st.lists(st.tuples(st.booleans(), st.floats(0, 1)), min_size=2))
def test_merged_bins_match_concatenation(rows: list[tuple[bool, float]]) -> None:
    """Součet foldů zachová stejné zprávy i jejich pravděpodobnosti."""
    middle = len(rows) // 2
    folds = [
        reliability_bins([y for y, _ in part], [p for _, p in part])
        for part in (rows[:middle], rows[middle:])
    ]
    expected = reliability_bins([y for y, _ in rows], [p for _, p in rows])
    for actual, oracle in zip(merged_bins(folds), expected, strict=True):
        assert (actual.index, actual.notes, actual.positives) == (
            oracle.index,
            oracle.notes,
            oracle.positives,
        )
        assert actual.probability_sum == pytest.approx(oracle.probability_sum)


def test_cross_fitted_brier_holds_out_whole_patients() -> None:
    """Promíchané zprávy zachovají pacienty i váhu jednotlivých zpráv."""
    fit = Mock(
        side_effect=lambda _scores, truth: Mock(
            probabilities=lambda queries: [sum(truth) / len(truth)] * len(queries)
        )
    )
    assert cross_fitted_brier(
        [1, 2, 3, 4, 5],
        [True, True, False, True, True],
        [1, 2, 1, 3, 3],
        [frozenset({1}), frozenset({2, 3})],
        fit,
    ) == pytest.approx(0.35)
    assert fit.call_args_list == [
        (([2, 4, 5], [True, True, True]),),
        (([1, 3], [True, False]),),
    ]


@pytest.mark.parametrize(
    ("platt", "isotonic", "expected"),
    [
        ((0.1, 0.1, 0.7), (0.2, 0.2, 0.2), CalibrationMethod.ISOTONIC),
        ((0.2, 0.2, 0.2), (0.1, 0.1, 0.7), CalibrationMethod.PLATT),
        ((0.2, 0.2, 0.2), (0.2, 0.2, 0.2), CalibrationMethod.PLATT),
    ],
)
def test_primary_method_is_lower_mean_brier_and_platt_on_tie(
    platt: tuple[float, ...], isotonic: tuple[float, ...], expected: CalibrationMethod
) -> None:
    """Rozhoduje průměr chyby, nikoli většina vítězných foldů."""
    assert (
        primary_method({
            CalibrationMethod.PLATT: platt,
            CalibrationMethod.ISOTONIC: isotonic,
        })
        is expected
    )
