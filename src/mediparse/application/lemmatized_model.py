"""Obal klasifikátoru, který započítává lemmatizaci do jeho volání."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from mediparse.application.ports.corpus import Lemmatizer, LemmatizerSource
    from mediparse.application.ports.experiment import ModelSource, TextClassifier
    from mediparse.domain.diagnosis import Diagnosis
    from mediparse.domain.evaluation import Classification
    from mediparse.domain.scoring_model import ScorePrecision


@dataclass(frozen=True)
class LemmatizedClassifier:
    """Lemmatizace každé zprávy před předáním klasifikátoru."""

    classifier: TextClassifier
    lemmatizer: Lemmatizer

    @property
    def precision(self) -> ScorePrecision:
        """Přesnost skóre vnitřního modelu."""
        return self.classifier.precision

    @property
    def parameter_count(self) -> int:
        """Počet naučených parametrů vnitřního modelu."""
        return self.classifier.parameter_count

    def classify(
        self, texts: Sequence[str]
    ) -> tuple[Mapping[Diagnosis, Classification], ...]:
        """Zlemmatizuje zprávy a určí jejich skóre.

        Returns:
            Klasifikace ve vstupním pořadí.
        """
        return self.classifier.classify([
            self.lemmatizer.lemmatize(text) for text in texts
        ])


@dataclass(frozen=True)
class LemmatizedModel:
    """Zdroj načítající klasifikátor i model lemmatizace při studeném startu."""

    model: ModelSource
    lemmatizer: LemmatizerSource

    def load(self) -> TextClassifier:
        """Načte oba modely pro měřenou inferenci.

        Returns:
            Klasifikátor s živou lemmatizací.
        """
        return LemmatizedClassifier(self.model.load(), self.lemmatizer.load())
