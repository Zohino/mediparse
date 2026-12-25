"""Kompaktní strom slovních n-gramů se součinem vah NB-SVM."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Self

import numpy as np

from mediparse.domain.diagnosis import Diagnosis

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from mediparse.infrastructure.nb_svm import NbSvmClassifier


@dataclass(frozen=True)
class WordNgramWeights:
    """Seřazené klíče uzlů a společné váhy pěti diagnóz."""

    words: Sequence[str]
    ngram_max: int
    keys: np.ndarray
    weights: np.ndarray
    intercepts: np.ndarray

    def __post_init__(self) -> None:
        """Odmítne neplatné rozměry, typy a poškozený základ stromu.

        Raises:
            ValueError: Váhy nebo klíče neodpovídají stromu slovníku.
        """
        base = len(self.words) + 1
        if (
            self.ngram_max < 1
            or self.keys.dtype != np.int64
            or self.keys.ndim != 1
            or not np.array_equal(self.keys[:base], np.arange(base))
            or not np.all(np.diff(self.keys) > 0)
        ):
            msg = "Klíče neodpovídají stromu slovních n-gramů."
            raise ValueError(msg)
        if (
            self.weights.dtype != np.float64
            or self.weights.shape != (len(self.keys), len(Diagnosis))
            or self.intercepts.dtype != np.float64
            or self.intercepts.shape != (len(Diagnosis),)
        ):
            msg = "Rozměry nebo typy vah neodpovídají stromu slovních n-gramů."
            raise ValueError(msg)

        if np.any(self.weights[0] != 0):
            msg = "Neznámý uzel musí mít nulové váhy."
            raise ValueError(msg)

    @cached_property
    def word_ids(self) -> Mapping[str, int]:
        """Přiřadí slovům čísla uzlů od jedné.

        Returns:
            Slovník bez uzlu neznámého slova.
        """
        return {word: index for index, word in enumerate(self.words, 1)}

    @classmethod
    def from_nb_svm(
        cls,
        vocabulary: Mapping[str, int],
        ngram_max: int,
        classifiers: Sequence[NbSvmClassifier],
    ) -> Self:
        """Složí strom včetně chybějících prefixů a součiny naučených vah.

        Returns:
            Strom se sloupci ve stejném pořadí jako klasifikátory.
        """
        grams = {tuple(gram.split(" ")): column for gram, column in vocabulary.items()}
        words = sorted({word for gram in grams for word in gram})
        base = len(words) + 1
        nodes: dict[tuple[str, ...], int] = {
            (word,): index for index, word in enumerate(words, 1)
        }
        keys = list(range(base))
        # max_df může odstranit prefix, jehož delší n-gram zůstává příznakem.
        prefixes = {gram[:size] for gram in grams for size in range(2, len(gram) + 1)}
        for size in range(2, ngram_max + 1):
            level = sorted(
                (nodes[gram[:-1]] * base + nodes[gram[-1:]], gram)
                for gram in prefixes
                if len(gram) == size
            )
            for key, gram in level:
                nodes[gram] = len(keys)
                keys.append(key)
        weights = np.zeros((len(keys), len(Diagnosis)), dtype=np.float64)
        rows = [nodes[gram] for gram in grams]
        columns = list(grams.values())
        for index, classifier in enumerate(classifiers):
            weights[rows, index] = (classifier.r_ * classifier.coef_.ravel())[columns]
        return cls(
            words,
            ngram_max,
            np.array(keys, dtype=np.int64),
            weights,
            np.array([classifier.intercept_[0] for classifier in classifiers]),
        )

    def texts(self) -> list[str]:
        """Složí texty uzlů v pořadí vah včetně prázdného neznámého uzlu.

        Returns:
            Texty unigramů i delších uzlů stromu.
        """
        texts = ["", *self.words]
        base = len(self.words) + 1
        for key in self.keys.tolist()[base:]:
            prefix, word = divmod(key, base)
            texts.append(texts[prefix] + " " + self.words[word - 1])
        return texts

    def score(self, tokens: Sequence[str]) -> np.ndarray:
        """Sečte váhy přítomných n-gramů bez ohledu na četnost.

        Returns:
            Skóre pěti diagnóz v pořadí sloupců vah.
        """
        ids = np.array(
            [self.word_ids.get(token, 0) for token in tokens], dtype=np.int64
        )
        nodes = ids
        features = [nodes]
        base = len(self.words) + 1
        for size in range(1, self.ngram_max):
            prefixes, suffixes = nodes[:-1], ids[size:]
            queries, inverse = np.unique(
                prefixes * base + suffixes, return_inverse=True
            )
            positions = np.searchsorted(self.keys, queries)
            positions[positions == len(self.keys)] = 0
            # Po neznámém prefixu pokračuje jen již přítomný kratší souvislý výraz;
            # np.unique jej při součtu nezapočte dvakrát.
            nodes = np.where(self.keys[positions] == queries, positions, 0)[inverse]
            features.append(nodes)
        return (
            self.weights[np.unique(np.concatenate(features))].sum(axis=0)
            + self.intercepts
        )
