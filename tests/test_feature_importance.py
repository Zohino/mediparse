"""Ruční orákula pořadí společných příznaků."""

import pytest

from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.feature_importance import (
    FeatureInfluence,
    FoldFeatures,
    rank_features,
)
from mediparse.domain.inputs import InvalidInputError


def test_ranks_match_hand_computation() -> None:
    """Průměry foldů nejsou vážené jejich velikostí."""
    folds = tuple(
        FoldFeatures(
            notes,
            tuple(
                FeatureInfluence(diagnosis, feature, influence, weight, count)
                for diagnosis in Diagnosis
                for feature, influence, weight, count in values
            ),
        )
        for notes, values in (
            (100, (("bb", 0.5, -1.0, 50), ("aa", 0.16, 0.5, 20), ("cc", 4.5, 9.0, 50))),
            (200, (("bb", 0.108, -0.6, 20), ("aa", 0.15, 0.3, 100))),
        )
    )
    ranked = rank_features(folds, 2)
    for index, diagnosis in enumerate(Diagnosis):
        bb, aa = ranked[index * 2 : index * 2 + 2]
        assert (bb.diagnosis, bb.feature, bb.rank, bb.notes, bb.evaluated_notes) == (
            diagnosis,
            "bb",
            1,
            70,
            300,
        )
        assert (
            bb.influence,
            bb.influence_min,
            bb.influence_max,
            bb.weight,
            bb.weight_min,
            bb.weight_max,
        ) == pytest.approx((0.304, 0.108, 0.5, -0.8, -1.0, -0.6))
        assert (aa.feature, aa.rank, aa.notes, aa.evaluated_notes) == (
            "aa",
            2,
            120,
            300,
        )
        assert (
            aa.influence,
            aa.influence_min,
            aa.influence_max,
            aa.weight,
            aa.weight_min,
            aa.weight_max,
        ) == pytest.approx((0.155, 0.15, 0.16, 0.4, 0.3, 0.5))


def test_ties_and_limit() -> None:
    """Rovnost rozhodne text a limit platí na diagnózu."""
    fold = FoldFeatures(
        10,
        tuple(
            FeatureInfluence(d, f, 0.1, 1.0, 2) for d in Diagnosis for f in ("ee", "dd")
        ),
    )
    assert [item.feature for item in rank_features((fold, fold), 1)] == ["dd"] * 5
    assert [item.feature for item in rank_features((fold, fold), 2)] == ["dd", "ee"] * 5


def test_candidates_are_intersected_per_diagnosis() -> None:
    """Kandidát jiné diagnózy nenahrazuje chybějící společný příznak."""
    first = FoldFeatures(
        10, tuple(FeatureInfluence(d, "aa", 0.1, 1.0, 2) for d in Diagnosis)
    )
    second = FoldFeatures(
        10,
        tuple(
            FeatureInfluence(d, "aa" if i == 0 else "bb", 0.1, 1.0, 2)
            for i, d in enumerate(Diagnosis)
        ),
    )
    with pytest.raises(InvalidInputError, match="nemá příznak společný"):
        rank_features((first, second), 2)
