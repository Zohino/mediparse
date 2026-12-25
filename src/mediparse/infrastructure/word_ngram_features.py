"""Měření výskytů a vlivu slovních příznaků uloženého NB-SVM."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import batched
from typing import TYPE_CHECKING

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.feature_importance import FeatureInfluence, FoldFeatures
from mediparse.domain.inputs import InvalidInputError
from mediparse.infrastructure.branch_model import WordNgramModel
from mediparse.infrastructure.tfidf_text import tfidf_vectorizer

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mediparse.infrastructure.branch_model_file import BranchModelDirectory


@dataclass(frozen=True)
class WordNgramFeatures:
    """Průměrný absolutní Linear SHAP nad odloženými zprávami."""

    model: BranchModelDirectory
    candidates: int

    def measure(self, texts: Sequence[str]) -> FoldFeatures:
        """Spočítá vliv 2p(1 - p)|w| a vybere kandidáty každé diagnózy.

        Pro x ∈ {0, 1} je průměr |w(x - p)| roven 2p(1 - p)|w|,
        tedy průměrný |Linear SHAP| při nezávislosti příznaků.

        Returns:
            Počty výskytů, váhy a vlivy nenulových kandidátů.

        Raises:
            InvalidInputError: Model není slovní NB-SVM.
        """
        model = self.model.load().model
        if not isinstance(model, WordNgramModel):
            msg = "Důležitost příznaků umí jen slovní NB-SVM."
            raise InvalidInputError(msg)
        vocabulary = model.ngrams.texts()[1:]
        vectorizer = CountVectorizer(
            analyzer=tfidf_vectorizer(
                model.normalization, ngram_range=(1, model.ngrams.ngram_max)
            ).build_analyzer(),
            vocabulary=vocabulary,
            binary=True,
        )
        counts = np.zeros(len(vocabulary), dtype=np.int64)
        # Matice celého foldu by měla stovky milionů prvků.
        for batch in batched(texts, 1000, strict=False):
            counts += np.asarray(vectorizer.transform(batch).sum(axis=0)).ravel()
        p = counts / len(texts)
        features = []
        for column, diagnosis in enumerate(Diagnosis):
            weights = model.ngrams.weights[1:, column]
            influence = 2 * p * (1 - p) * np.abs(weights)
            features.extend(
                FeatureInfluence(
                    diagnosis,
                    vocabulary[index],
                    float(influence[index]),
                    float(weights[index]),
                    int(counts[index]),
                )
                for index in np.argsort(-influence, kind="stable")[: self.candidates]
                if influence[index] > 0
            )
        return FoldFeatures(len(texts), tuple(features))
