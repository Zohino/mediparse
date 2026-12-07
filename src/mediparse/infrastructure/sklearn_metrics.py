"""Metriky binární klasifikace z knihovního výpočtu scikit-learn."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

from mediparse.domain.evaluation import DecisionMetrics, RankingMetrics

if TYPE_CHECKING:
    from collections.abc import Sequence


@dataclass(frozen=True)
class SklearnScorer:
    """Metriky pozitivní třídy včetně ROC-AUC a PR-AUC."""

    @staticmethod
    def decision(truth: Sequence[bool], predicted: Sequence[bool]) -> DecisionMetrics:
        """Spočte precision, recall, F1 a accuracy.

        Nedefinované precision, recall a F1 jsou 0.0. AUC potřebuje obě třídy
        pravdy, což zajišťuje volající.

        Returns:
            Metriky pozitivní třídy.
        """
        precision, recall, f1, _ = precision_recall_fscore_support(
            list(truth), list(predicted), average="binary", zero_division=0.0
        )
        return DecisionMetrics(
            float(precision),
            float(recall),
            float(f1),
            float(accuracy_score(list(truth), list(predicted))),
        )

    @staticmethod
    def ranking(truth: Sequence[bool], scores: Sequence[float]) -> RankingMetrics:
        """Spočte ROC-AUC a average precision jednoho foldu.

        Returns:
            Metriky pořadí skóre.
        """
        return RankingMetrics(
            float(roc_auc_score(list(truth), list(scores))),
            float(average_precision_score(list(truth), list(scores))),
        )
