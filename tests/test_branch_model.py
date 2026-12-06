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
from mediparse.infrastructure.branch_model import (
    BranchTrainers,
    SklearnBranchTrainer,
    TfidfModel,
)
from mediparse.infrastructure.sklearn_stage import SklearnStageScorer
from tests.branch_support import branch_config, branch_training
from tests.model_support import diagnosis_notes, parsed_training_config, separable_notes

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize(
    ("name", "nondefault"),
    [
        ("word/nb_svm", False),
        ("word/nb_svm", True),
        ("word/logreg", True),
        ("char_wb/nb_svm", True),
        ("char_wb/logreg", True),
        ("w2v/linear_svm", False),
        ("tok/multirescnn", False),
    ],
)
def test_trained_branch_scores_match_stage_scorer(
    name: str, tmp_path: Path, *, nondefault: bool
) -> None:
    """Skóre splní tolerance briefu vůči samostatnému scoreru."""
    if name == "tok/multirescnn":
        pytest.importorskip("torch")
    representation = name.split("/", maxsplit=1)[0]
    overrides = (
        {
            f"{representation}.{key}": value
            for key, value in {
                "ngram_min": 2 if representation == "char_wb" else 1,
                "ngram_max": 4,
                "min_df": 2,
                "max_df": 0.9,
                "sublinear_tf": False,
            }.items()
        }
        if nondefault
        else {}
    )
    model, _, config, params, fold = branch_training(
        name, tmp_path, overrides=overrides
    )
    if nondefault and representation == "word":
        assert isinstance(model, TfidfModel)
        assert "visit" not in model.vectorizer.vocabulary_

    scorer = SklearnStageScorer(
        config, {r.name: None for r in config.representations}, 7, tmp_path, Mock()
    )
    expected = scorer.score_folds(params, [fold])[0].scores
    actual = model.scores([n.text for n in fold.test])
    for diagnosis in Diagnosis:
        if name == "tok/multirescnn":
            assert np.array_equal(actual[diagnosis], expected[diagnosis])
        else:
            assert np.allclose(
                actual[diagnosis], expected[diagnosis], rtol=1e-9, atol=1e-12
            )


def test_unsupported_branch_is_refused(tmp_path: Path) -> None:
    """LightGBM ještě nemá uložení evaluace."""
    config = branch_config("word/nb_svm")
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


def test_factory_preserves_seed_in_word2vec_scores(tmp_path: Path) -> None:
    """Továrna reprodukuje přímý trénink daného seedu a rozliší seedy 0 a 1."""
    stage = branch_config("w2v/linear_svm")
    branch = stage.branches[0]
    params = branch.default_params() | {"w2v.vector_size": 200, "linear_svm.C": 0.001}
    notes = diagnosis_notes(separable_notes(10))
    texts = [note.text for note in notes]
    labels = {d: [note.has_label(d) for note in notes] for d in Diagnosis}
    factory = BranchTrainers(tmp_path)
    results = []
    for seed in (0, 0, 1):
        config = parsed_training_config(seed=seed, parameters=params)
        fitted = factory.create(config, stage, None).fit(texts, labels, texts, labels)
        direct = SklearnBranchTrainer(branch, params, None, seed, tmp_path, None).fit(
            texts, labels, texts, labels
        )
        assert fitted.scores(texts) == direct.scores(texts)
        results.append(fitted.scores(texts))
    assert results[0] == results[1]
    assert results[0] != results[2]
