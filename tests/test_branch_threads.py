"""Nároky větví odpovídají configu a skutečnému estimátoru."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

import pytest

from mediparse.domain.representation import ClassifierFamily, Word2VecRepresentation
from mediparse.infrastructure.branch_threads import branch_threads
from mediparse.infrastructure.sklearn_families import classifier_estimator
from mediparse.infrastructure.stage_config import load_stage_config
from tests.support import REPOSITORY


@pytest.mark.parametrize("stage", ["classical", "embeddings"])
def test_branch_threads(stage: str, tmp_path: Path) -> None:
    """Word2vec používá 16 vláken, LightGBM n_jobs, ostatní rodiny jedno."""
    config = load_stage_config(REPOSITORY / f"config/stage_{stage}.json")
    for branch in config.branches:
        expected = (
            16 if isinstance(branch.representation, Word2VecRepresentation) else 1
        )
        if branch.family.family in {
            ClassifierFamily.LIGHTGBM,
            ClassifierFamily.LIGHTGBM_LSA,
        }:
            expected = max(
                expected,
                classifier_estimator(branch.family.family, 0, tmp_path).get_params()[
                    "n_jobs"
                ],
            )
        assert branch_threads(branch) == expected
