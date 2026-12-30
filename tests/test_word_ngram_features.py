"""Ruční počty přítomnosti a příspěvků slovního NB-SVM."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from mediparse.domain.clinical_text import TextNormalization
from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.inputs import InvalidInputError
from mediparse.infrastructure.branch_model import WordNgramModel
from mediparse.infrastructure.branch_model_file import BranchModelDirectory
from mediparse.infrastructure.word_ngram_features import WordNgramFeatures
from tests.branch_support import branch_training
from tests.word_ngram_support import hand_word_ngrams

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize("candidates", [2, 10])
def test_influence_matches_mean_contribution(tmp_path: Path, candidates: int) -> None:
    """Opakování slova se nepočítá a všudypřítomné slovo nemá vliv."""
    directory = BranchModelDirectory(tmp_path / "model")
    directory.save(
        WordNgramModel("word/nb_svm", hand_word_ngrams(), None),
        dict.fromkeys(Diagnosis, 0.5),
    )
    result = WordNgramFeatures(directory).measure(
        ["aa bb aa"] * 10 + ["aa bb"] * 5 + ["bb cc"] * 5, candidates
    )
    assert result.notes == 20
    for multiplier, diagnosis in enumerate(Diagnosis, 1):
        features = [item for item in result.features if item.diagnosis == diagnosis]
        expected = [
            ("aa bb aa", 10, 1000.0, 500.0),
            ("aa bb", 15, 100.0, 37.5),
            ("aa", 15, 1.0, 0.375),
        ]
        assert [(item.feature, item.notes) for item in features] == [
            (name, count) for name, count, _, _ in expected[:candidates]
        ]
        assert [item.weight for item in features] == pytest.approx([
            weight * multiplier for _, _, weight, _ in expected[:candidates]
        ])
        assert [item.influence for item in features] == pytest.approx([
            influence * multiplier for _, _, _, influence in expected[:candidates]
        ])


def test_other_model_is_refused(tmp_path: Path) -> None:
    """Znakový model nelze vykládat jako slovní strom."""
    model, *_ = branch_training("char_wb/nb_svm", tmp_path)
    directory = BranchModelDirectory(tmp_path / "model")
    directory.save(model, dict.fromkeys(Diagnosis, 0.5))
    with pytest.raises(InvalidInputError, match="jen slovní NB-SVM"):
        WordNgramFeatures(directory).measure(("aa bb",), 10)


def test_normalized_counts_accumulate_across_batches(tmp_path: Path) -> None:
    """Rozvinutí zkratky i součet dávek odpovídají ručnímu podílu 0,75."""
    directory = BranchModelDirectory(tmp_path / "model")
    directory.save(
        WordNgramModel(
            "word/nb_svm",
            hand_word_ngrams(),
            TextNormalization(acronyms={"AB": "aa bb"}, variants={}),
        ),
        dict.fromkeys(Diagnosis, 0.5),
    )
    result = WordNgramFeatures(directory).measure(
        ["AB aa"] * 1200 + ["bb cc"] * 400, 10
    )
    assert result.notes == 1600
    features = [
        item for item in result.features if item.diagnosis == Diagnosis.DIABETES
    ]
    assert [(item.feature, item.notes) for item in features] == [
        ("aa bb aa", 1200),
        ("aa bb", 1200),
        ("aa", 1200),
    ]
    assert [item.influence for item in features] == pytest.approx([375, 37.5, 0.375])
