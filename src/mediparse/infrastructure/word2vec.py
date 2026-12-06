"""Trénink slovních vektorů gensim bez ztráty dlouhých dokumentů."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import batched
from typing import TYPE_CHECKING

import numpy as np
from gensim.models import KeyedVectors, Word2Vec
from gensim.models.word2vec import MAX_WORDS_IN_BATCH
from sklearn.preprocessing import StandardScaler

from mediparse.domain.inputs import InvalidInputError
from mediparse.infrastructure.tfidf_text import require_tokens

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from mediparse.domain.tuning import ParamValue


def trained_vectors(
    options: Mapping[str, ParamValue], documents: Sequence[list[str]]
) -> KeyedVectors:
    """Naučí slovní vektory se zachováním tokenů dlouhých dokumentů.

    Returns:
        Vektory slov trénovacího slovníku.

    Raises:
        InvalidInputError: Žádné slovo nedosáhne min_count.
    """
    # Gensim slova za 10 000. pozicí věty tiše zahodí; kusy zachovají všechny tokeny.
    sentences = [
        list(chunk)
        for tokens in documents
        for chunk in batched(tokens, MAX_WORDS_IN_BATCH, strict=False)
    ]
    model = Word2Vec(**options)
    model.build_vocab(sentences)
    # Gensim prázdný slovník neodmítne, train by pak skončil nesrozumitelným RuntimeError.
    if not model.wv.index_to_key:
        msg = "Žádné slovo nedosáhlo min_count, slovník word2vec by byl prázdný."
        raise InvalidInputError(msg)
    model.train(sentences, total_examples=model.corpus_count, epochs=model.epochs)
    return model.wv


def mean_vectors(vectors: KeyedVectors, documents: Sequence[list[str]]) -> np.ndarray:
    """Zprůměruje původní vektory slov každého dokumentu.

    Returns:
        Matice průměrů, pro prázdný dokument nulový vektor.
    """
    # Výchozí pre_normalize=True by průměrovalo jednotkové vektory místo vektorů slov.
    return np.array([
        vectors.get_mean_vector(tokens, pre_normalize=False)
        if tokens
        else np.zeros(vectors.vector_size, dtype=np.float32)
        for tokens in documents
    ])


@dataclass(frozen=True)
class Word2VecFeatures:
    """Naučené slovní vektory a standardizace jejich dokumentových průměrů."""

    vectors: KeyedVectors
    scaler: StandardScaler

    @classmethod
    def fit(
        cls, options: Mapping[str, ParamValue], documents: Sequence[list[str]]
    ) -> Word2VecFeatures:
        """Naučí slovník i standardizaci pouze na fit dokumentech.

        Returns:
            Naučená reprezentace.
        """
        require_tokens(documents)
        vectors = trained_vectors(options, documents)
        return cls(vectors, StandardScaler().fit(mean_vectors(vectors, documents)))

    def transform(self, documents: Sequence[list[str]]) -> np.ndarray:
        """Transformuje dokumenty bez změny reprezentace.

        Returns:
            Standardizované průměry slovních vektorů.
        """
        return self.scaler.transform(mean_vectors(self.vectors, documents))
