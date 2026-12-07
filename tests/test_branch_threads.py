"""Nároky větví odpovídají configu a skutečnému estimátoru."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from mediparse.domain.representation import Word2VecRepresentation
from mediparse.infrastructure.branch_threads import branch_threads
from mediparse.infrastructure.sklearn_families import classifier_estimator
from mediparse.infrastructure.stage_config import load_stage_config
from tests.support import REPOSITORY

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize("stage", ["classical", "embeddings"])
def test_branch_threads(stage: str, tmp_path: Path) -> None:
    """Nároky větve pokrývají workery reprezentace i n_jobs estimátoru."""
    config = load_stage_config(REPOSITORY / f"config/stage_{stage}.json")
    for branch in config.branches:
        expected = max(
            branch.representation.workers
            if isinstance(branch.representation, Word2VecRepresentation)
            else 1,
            classifier_estimator(branch.family.family, 0, tmp_path)
            .get_params()
            .get("n_jobs")
            or 1,
        )
        assert branch_threads(branch) == expected
