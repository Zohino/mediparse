"""Metriky z knihovního výpočtu: známé hodnoty a nedefinované případy."""

from __future__ import annotations

import pytest

from mediparse.infrastructure.sklearn_metrics import SklearnScorer


def test_scorer_on_known_example() -> None:
    """Dvě ze tří pozitivních, jeden falešný poplach."""
    truth = [True, True, True, False, False]
    predicted = [True, True, False, True, False]

    metrics = SklearnScorer().decision(truth, predicted)

    assert metrics.precision == pytest.approx(2 / 3)
    assert metrics.recall == pytest.approx(2 / 3)
    assert metrics.f1 == pytest.approx(2 / 3)
    assert metrics.accuracy == pytest.approx(3 / 5)


def test_scorer_auc_on_hand_computable_example() -> None:
    """Ze čtyř párů pozitivní a negativní jsou tři seřazené správně."""
    truth = [True, True, False, False]
    scores = [0.9, 0.4, 0.5, 0.1]

    metrics = SklearnScorer().ranking(truth, scores)

    assert metrics.roc_auc == pytest.approx(3 / 4)
    assert metrics.pr_auc == pytest.approx(0.5 * 1.0 + 0.5 * 2 / 3)


def test_scorer_without_predicted_positives_is_zero() -> None:
    """Bez predikovaných pozitivních je přesnost 0.0 a bez varování."""
    metrics = SklearnScorer().decision([True, False], [False, False])

    assert (metrics.precision, metrics.recall, metrics.f1) == (0.0, 0.0, 0.0)
    assert metrics.accuracy == pytest.approx(0.5)


def test_ranking_of_fold() -> None:
    """Fold 1 příkladu A má ROC 0,6 a AP 0,8."""
    result = SklearnScorer().ranking(
        [True] * 5 + [False] * 5,
        [10.9, 10.1, 10.9, 10.1, 10.9, 10.8, 10.2, 10.8, 10.2, 10.8],
    )
    assert result.roc_auc == pytest.approx(0.6)
    assert result.pr_auc == pytest.approx(0.8)


def test_decision_of_pooled_predictions() -> None:
    """Sloučený příklad A má TP 8, FP 3, FN 2 a TN 7."""
    result = SklearnScorer().decision(
        [True] * 5 + [False] * 5 + [True] * 5 + [False] * 5,
        [True] * 5 + [False] * 5 + [True, False, True, False, True] * 2,
    )
    assert result.precision == pytest.approx(0.72727273)
    assert result.recall == pytest.approx(0.8)
    assert result.f1 == pytest.approx(0.76190476)
    assert result.accuracy == pytest.approx(0.75)
