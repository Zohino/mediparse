"""Shoda tréninku evaluace s orákulem scoreru ladění."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import Mock

import numpy as np
import pytest

from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.representation import ClassifierFamily
from mediparse.domain.stage_tuning import Branch
from mediparse.infrastructure.branch_model import SklearnBranchTrainer
from mediparse.infrastructure.sklearn_stage import SklearnStageScorer
from tests.branch_support import branch_config, branch_training

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize("kind", ["tfidf", "word2vec", "multirescnn", "logreg"])
def test_trained_branch_scores_match_stage_scorer(kind: str, tmp_path: Path) -> None:
    """Skóre splní tolerance briefu vůči samostatnému scoreru."""
    if kind == "multirescnn":
        pytest.importorskip("torch")
    model, _, config, params, fold = branch_training(kind, tmp_path)
    scorer = SklearnStageScorer(
        config, {r.name: None for r in config.representations}, 7, tmp_path, Mock()
    )
    expected = scorer.score_folds(params, [fold])[0].scores
    actual = model.scores([n.text for n in fold.test])
    for diagnosis in Diagnosis:
        if kind == "multirescnn":
            assert np.array_equal(actual[diagnosis], expected[diagnosis])
        else:
            assert np.allclose(
                actual[diagnosis], expected[diagnosis], rtol=1e-9, atol=1e-12
            )


def test_unsupported_branch_is_refused(tmp_path: Path) -> None:
    """LightGBM ještě nemá uložení evaluace."""
    config, _ = branch_config("tfidf")
    original = next(b for b in config.branches if b.name == "word/lightgbm_lsa")
    branch = Branch(
        original.representation,
        original.family.model_copy(update={"family": ClassifierFamily.LIGHTGBM}),
    )
    trainer = SklearnBranchTrainer(
        branch, branch.default_params(), None, 7, tmp_path, None
    )
    with pytest.raises(InvalidInputError, match="word/lightgbm"):
        trainer.fit(
            ["text"],
            {d: [True] for d in Diagnosis},
            ["text"],
            {d: [False] for d in Diagnosis},
        )
