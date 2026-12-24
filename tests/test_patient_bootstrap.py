"""Ruční distribuční orákula párového bootstrapu po pacientech."""

from __future__ import annotations

import pytest

from mediparse.domain.bootstrap import BootstrapPlan
from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.quality import ConfusionCounts, PatientOutcome
from mediparse.infrastructure.patient_bootstrap import (
    PatientF1Bootstrap,
    PatientQualityBootstrap,
)


@pytest.mark.parametrize(
    ("confidence", "baseline", "tuned", "difference"),
    [
        (0.95, (0, 1), (0, 1), (0, 1 / 3)),
        (0.6, (0, 1), (0, 1), (0, 1 / 3)),
        (0.4, (2 / 3, 2 / 3), (1, 1), (0, 1 / 3)),
    ],
)
def test_paired_intervals(
    confidence: float,
    baseline: tuple[float, float],
    tuned: tuple[float, float],
    difference: tuple[float, float],
) -> None:
    """Kvantily odpovídají úplnému výčtu čtyř losování dvou pacientů."""
    result = PatientF1Bootstrap().intervals(
        [1, 2],
        [True, False],
        [True, True],
        [True, False],
        BootstrapPlan(resamples=2000, confidence=confidence, seed=0),
    )
    assert (result.baseline.low, result.baseline.high) == pytest.approx(baseline)
    assert (result.candidate.low, result.candidate.high) == pytest.approx(tuned)
    assert (result.difference.low, result.difference.high) == pytest.approx(difference)


def test_resamples_patients_not_mentions() -> None:
    """Jediný pacient vždy dodá celé TP 2, FP 1 a FN 1."""
    result = PatientF1Bootstrap().intervals(
        [1, 1, 1, 1],
        [True, True, False, True],
        [True, True, True, False],
        [True, True, True, False],
        BootstrapPlan(resamples=2000, confidence=0.95, seed=0),
    )
    assert (result.baseline.low, result.baseline.high) == pytest.approx((2 / 3, 2 / 3))
    assert (result.candidate.low, result.candidate.high) == pytest.approx((
        2 / 3,
        2 / 3,
    ))
    assert (result.difference.low, result.difference.high) == pytest.approx((0, 0))


def test_seeded_intervals_ignore_input_order() -> None:
    """Stejný seed a pacienti dají stejné intervaly i při obrácení míst."""
    subjects = [p for p in range(12) for _ in range(p % 4 + 1)]
    truth = [i % 3 == 0 for i in range(len(subjects))]
    baseline = [i % 2 == 0 for i in range(len(subjects))]
    tuned = [i % 5 < 2 for i in range(len(subjects))]
    plan = BootstrapPlan(resamples=2000, confidence=0.95, seed=0)
    bootstrap = PatientF1Bootstrap()
    assert bootstrap.intervals(
        subjects, truth, baseline, tuned, plan
    ) == bootstrap.intervals(
        subjects[::-1], truth[::-1], baseline[::-1], tuned[::-1], plan
    )


@pytest.mark.parametrize("confidence", [0.95, 0.4])
def test_quality_estimates_match_enumeration(confidence: float) -> None:
    """Dva různě velcí pacienti odpovídají ručně vyčísleným čtyřem losováním."""
    rows = {}
    for row_id, diabetes in (("a", (0, 1, 1)), ("b", (1, 0, 1))):
        rows[row_id] = {
            1: PatientOutcome(
                0,
                2,
                {
                    diagnosis: ConfusionCounts(
                        *((2, 0, 0) if diagnosis is Diagnosis.DIABETES else (1, 0, 0))
                    )
                    for diagnosis in Diagnosis
                },
            ),
            2: PatientOutcome(
                1,
                4,
                {
                    diagnosis: ConfusionCounts(
                        *(diabetes if diagnosis is Diagnosis.DIABETES else (1, 0, 0))
                    )
                    for diagnosis in Diagnosis
                },
            ),
        }
    result = PatientQualityBootstrap().estimates(
        rows,
        (("a", "b"),),
        BootstrapPlan(resamples=2000, confidence=confidence, seed=0),
    )
    expected = (
        (
            (2 / 3, 0, 1),
            (14 / 15, 4 / 5, 1),
            (1 / 6, 0, 1 / 4),
            (1 / 6, 0, 1 / 4),
            (1 / 3, 0, 1 / 2),
        ),
        (
            (6 / 7, 2 / 3, 1),
            (34 / 35, 14 / 15, 1),
            (1 / 6, 0, 1 / 4),
            (0, 0, 0),
            (1 / 6, 0, 1 / 4),
        ),
        (
            (4 / 21, 0, 2 / 3),
            (4 / 105, 0, 2 / 15),
            (0, 0, 0),
            (-1 / 6, -1 / 4, 0),
            (-1 / 6, -1 / 4, 0),
        ),
    )
    for estimates, oracle in zip(
        (*result.rows, *result.differences), expected, strict=True
    ):
        for estimate, (point, low, high) in zip(
            (estimates[0], *estimates[5:]), oracle, strict=True
        ):
            assert estimate.estimate == pytest.approx(point)
            assert (estimate.fold_min, estimate.fold_max) == pytest.approx((low, high))
            assert (estimate.interval.low, estimate.interval.high) == pytest.approx(
                (low, high) if confidence > 0.9 else (point, point)
            )
