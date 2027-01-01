"""Ruční sdružení porušujících dvojic a meze izotonické regrese."""

from itertools import pairwise

import pytest
from hypothesis import given
from hypothesis import strategies as st

from mediparse.infrastructure.isotonic_calibrator import IsotonicCalibrator


def test_isotonic_matches_manual_pooling() -> None:
    """Skóre dva a tři sdílejí průměr, mezi schody je interpolace."""
    scaling = IsotonicCalibrator().fit(
        [1, 2, 3, 4, 5, 6], [False, True, False, True, True, True]
    )
    assert scaling.probabilities([0, 2, 2.5, 3.5, 9]) == pytest.approx([
        0,
        0.5,
        0.5,
        0.75,
        1,
    ])


def test_equal_scores_share_their_average() -> None:
    """Shodné skóre má pravděpodobnost rovnou podílu pozitivních."""
    scaling = IsotonicCalibrator().fit([1, 1, 2], [False, True, True])
    assert scaling.probabilities([1, 2]) == pytest.approx([0.5, 1])


@given(st.lists(st.tuples(st.floats(-1e3, 1e3), st.booleans()), min_size=2))
def test_probabilities_are_bounded_and_monotone(rows: list[tuple[float, bool]]) -> None:
    """Konečná skóre dávají neklesající pravděpodobnosti v jednotkovém intervalu."""
    scores = [score for score, _ in rows]
    scaling = IsotonicCalibrator().fit(scores, [truth for _, truth in rows])
    probabilities = scaling.probabilities(sorted(scores))
    assert all(0 <= probability <= 1 for probability in probabilities)
    assert all(left <= right + 1e-12 for left, right in pairwise(probabilities))


def test_interpolation_rounding_is_clipped_to_one() -> None:
    """Zaokrouhlení mezi učicími body nesmí překročit jednotkový interval."""
    scaling = IsotonicCalibrator().fit(
        [
            0.0007763766728819744,
            -0.010451085572251153,
            -0.009574343577820483,
            -0.012895114241846964,
        ],
        [True, False, False, True],
    )
    assert scaling.probabilities([0.0007763766728819743]) == [1.0]
