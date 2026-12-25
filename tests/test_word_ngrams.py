"""Skóre stromu proti ručnímu výpočtu a nezávislé cestě NB-SVM."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from mediparse.infrastructure.nb_svm import NbSvmClassifier
from mediparse.infrastructure.tfidf_text import tfidf_vectorizer
from mediparse.infrastructure.word_ngrams import WordNgramWeights
from tests.word_ngram_support import hand_word_ngrams


def test_scores_match_hand_computation() -> None:
    """Přítomnost n-gramů dává ručně sečtené váhy bez přeskakování neznámých slov."""
    weights = hand_word_ngrams()
    for text, expected in (
        ("aa bb aa", 1111.5),
        ("aa aa", 1.5),
        ("aa xx bb", 11.5),
        ("bb aa", 11.5),
        ("", 0.5),
        ("aa bb bb", 111.5),
    ):
        assert weights.score(text.split())[0] == expected
    assert weights.score(["aa", "bb", "aa"])[1] == 2222


@pytest.mark.parametrize("ngram_range", [(1, 3), (2, 3), (1, 4)])
@given(
    st.lists(
        st.sampled_from(["aa", "bb", "cc", "dd", "ee", "ff", "gg", "hh", "xx"]),
        max_size=14,
    )
)
def test_matches_nb_svm_over_vectorizer(
    ngram_range: tuple[int, int], tokens: list[str]
) -> None:
    """Pět odlišných klasifikátorů zachová skóre i přes chybějící unigram aa."""
    documents = [
        "aa bb cc dd",
        "aa cc ee ff",
        "aa dd ff gg",
        "aa ee gg bb",
        "aa ff bb cc",
        "aa gg dd ee",
        "aa bb ee gg",
        "aa cc ff dd",
        "bb cc dd ee",
        "dd ee ff gg",
    ]
    vectorizer = tfidf_vectorizer(None, ngram_range=ngram_range, max_df=0.7)
    matrix = vectorizer.fit_transform(documents)
    assert "aa" not in vectorizer.vocabulary_
    assert "aa bb" in vectorizer.vocabulary_
    classifiers = [
        NbSvmClassifier(random_state=7).fit(
            matrix, [row % 5 == index for row in range(10)]
        )
        for index in range(5)
    ]
    weights = WordNgramWeights.from_nb_svm(
        vectorizer.vocabulary_, ngram_range[1], classifiers
    )
    nonzero = {
        text
        for text, values in zip(weights.texts(), weights.weights, strict=True)
        if np.any(values != 0)
    }
    assert nonzero == {
        text
        for text, column in vectorizer.vocabulary_.items()
        if any(
            (classifier.r_ * classifier.coef_.ravel())[column] != 0
            for classifier in classifiers
        )
    }
    text_matrix = vectorizer.transform([" ".join(tokens)])
    expected = [
        classifier.decision_function(text_matrix)[0] for classifier in classifiers
    ]
    np.testing.assert_allclose(weights.score(tokens), expected, rtol=0, atol=1e-9)
