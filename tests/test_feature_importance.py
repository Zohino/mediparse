"""Ruční orákula pořadí společných příznaků."""

from __future__ import annotations

from dataclasses import fields
from typing import TYPE_CHECKING

import pyarrow.parquet as pq
import pytest

from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.feature_importance import (
    FeatureImportanceRecord,
    FeatureInfluence,
    FoldFeatures,
    RankedFeature,
    rank_features,
)
from mediparse.domain.inputs import InvalidInputError
from mediparse.infrastructure.feature_importance_table import (
    FEATURE_IMPORTANCE_SCHEMA,
    ParquetFeatureImportanceTable,
)
from tests.manifest_support import CONTRACTS

if TYPE_CHECKING:
    from pathlib import Path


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
    baseline = tuple(FeatureInfluence(d, "baseline", 0.05, 0.5, 1) for d in Diagnosis)
    ranked = rank_features(
        (
            FoldFeatures(10, first.features + baseline),
            FoldFeatures(10, second.features + baseline),
        ),
        2,
    )
    assert [
        (item.diagnosis, item.feature) for item in ranked if item.feature == "aa"
    ] == [(Diagnosis.DIABETES, "aa")]


FEATURE_FIXTURE_ROWS = tuple(
    FeatureImportanceRecord(
        "en-classical",
        RankedFeature(
            diagnosis,
            rank,
            feature,
            influence,
            low,
            high,
            weight,
            weight_low,
            weight_high,
            notes,
            300,
        ),
        "a" * 64,
        "c" * 64,
        "b" * 64,
        "c" * 64,
    )
    for diagnosis, first in (
        (Diagnosis.DIABETES, "metformin"),
        (Diagnosis.ATRIAL_FIBRILLATION, "atrial fibrillation"),
    )
    for rank, feature, influence, low, high, weight, weight_low, weight_high, notes in (
        (1, first, 0.155, 0.15, 0.16, 0.4, 0.3, 0.5, 120),
        (2, "no __num__", 0.1, 0.09, 0.11, -0.8, -1.0, -0.6, 70),
        (3, "term three", 0.09, 0.08, 0.10, 0.2, 0.1, 0.3, 30),
        (4, "term four", 0.08, 0.07, 0.09, 0.2, 0.1, 0.3, 30),
        (5, "term five", 0.07, 0.06, 0.08, 0.2, 0.1, 0.3, 30),
        (6, "term six", 0.06, 0.05, 0.07, 0.2, 0.1, 0.3, 30),
    )
)


def test_fixture_matches_writer(tmp_path: Path) -> None:
    """Fixture pro R zachovává bajty zapisovače a úplné veřejné schéma."""
    output = tmp_path / "feature_importance.parquet"
    ParquetFeatureImportanceTable(output).write(FEATURE_FIXTURE_ROWS)
    assert (
        output.read_bytes() == (CONTRACTS / "feature_importance.parquet").read_bytes()
    )
    assert pq.read_schema(output) == FEATURE_IMPORTANCE_SCHEMA
    assert FEATURE_IMPORTANCE_SCHEMA.names == [
        "row_id",
        *(field.name for field in fields(RankedFeature)),
        "evaluation_manifest_sha256",
        "metrics_sha256",
        "dataset_sha256",
        "split_sha256",
    ]
