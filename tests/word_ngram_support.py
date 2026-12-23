"""Ruční strom pro ověření skóre a počtu parametrů."""

import numpy as np

from mediparse.infrastructure.word_ngrams import WordNgramWeights


def hand_word_ngrams() -> WordNgramWeights:
    """Sestaví dvě slova a dva delší n-gramy s ručně zvolenými vahami.

    Returns:
        Strom aa, bb, aa bb a aa bb aa.
    """
    return WordNgramWeights(
        ["aa", "bb"],
        3,
        np.array([0, 1, 2, 5, 10], dtype=np.int64),
        np.array([0, 1, 10, 100, 1000], dtype=np.float64)[:, None]
        * np.arange(1, 6)[None, :],
        np.array([0.5, 0, 0, 0, 0]),
    )
