"""Use case evaluace: metriky predikcí proti labelům kohorty po diagnóze a řádku matice."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import chain
from typing import TYPE_CHECKING, Protocol

from mediparse.domain.evaluation import (
    DiagnosisMetrics,
    ensure_both_classes,
    ensure_complete_folds,
    ensure_min_cell,
    ensure_unique_keys,
    fold_spread,
    truth_of,
)
from mediparse.domain.inputs import InvalidInputError

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mediparse.application.ports.experiment import (
        InputTable,
        PredictionSource,
        Scorer,
        SplitSource,
    )
    from mediparse.domain.diagnosis import Diagnosis
    from mediparse.domain.evaluation import FoldSpread, Prediction


class MetricsSink(Protocol):
    """Výstup metrik evaluace."""

    def write(self, metrics: Sequence[DiagnosisMetrics]) -> None:
        """Zapíše metriky."""


@dataclass(frozen=True)
class ModelEvaluation:
    """Metriky na diagnózu a řádek matice z predikcí a labelů zpráv kohorty."""

    predictions: Sequence[PredictionSource]
    table: InputTable
    split: SplitSource
    scorer: Scorer
    metrics: MetricsSink

    def run(self) -> tuple[DiagnosisMetrics, ...]:
        """Seskupí predikce podle řádku matice a diagnózy, spočte a zapíše metriky.

        Metriky po prahu slévají zprávy všech foldů skupiny. AUC se počítá
        zvlášť po foldech a shrnuje průměrem a výběrovou SD.

        Predikce každého foldu musí pokrývat přesně testovací zprávy foldu podle
        splitu, jinak by metriky vznikly nad jinou množinou, než jakou split určil.
        Pravda se odvozuje z labelů těchto zpráv v kohortě.

        Returns:
            Metriky seřazené podle řádku matice a diagnózy.

        Raises:
            InvalidInputError: Predikce jsou prázdné, opakuje se klíč predikce,
                nepokrývají přesně test foldu nebo některá skupina nemá obě třídy
                pravdy podle labelů kohorty nebo nesplní sloučený práh stability.
        """
        items = tuple(chain.from_iterable(source.read() for source in self.predictions))
        if not items:
            msg = "Soubor predikcí je prázdný."
            raise InvalidInputError(msg)
        # Před úplností: porovnání množin duplicitu sloučí a neohlásila by se.
        ensure_unique_keys(items)
        notes = self.table.read()
        ensure_complete_folds(items, notes, self.split.read().split)
        truth = truth_of(items, notes)
        groups: defaultdict[tuple[str, Diagnosis], list[tuple[Prediction, bool]]] = (
            defaultdict(list)
        )
        for item, is_positive in zip(items, truth, strict=True):
            groups[item.row_id, item.diagnosis].append((item, is_positive))
        for (_, diagnosis), group in groups.items():
            ensure_min_cell(diagnosis, [truth for _, truth in group])
            for fold in sorted({item.fold for item, _ in group}):
                ensure_both_classes(
                    diagnosis,
                    fold,
                    [truth for item, truth in group if item.fold == fold],
                )
        metrics = []
        for (row_id, diagnosis), group in sorted(groups.items()):
            metrics.append(
                DiagnosisMetrics(
                    row_id,
                    diagnosis,
                    len(group),
                    sum(truth for _, truth in group),
                    self.scorer.decision(
                        [truth for _, truth in group],
                        [item.predicted for item, _ in group],
                    ),
                    *self._ranking(group),
                )
            )
        result = tuple(metrics)
        self.metrics.write(result)
        return result

    def _ranking(
        self, group: Sequence[tuple[Prediction, bool]]
    ) -> tuple[FoldSpread, FoldSpread]:
        by_fold = defaultdict(list)
        for item, truth in group:
            by_fold[item.fold].append((item.score, truth))
        rankings = []
        for _, fold in sorted(by_fold.items()):
            rankings.append(
                self.scorer.ranking(
                    [truth for _, truth in fold], [score for score, _ in fold]
                )
            )
        return (
            fold_spread([item.roc_auc for item in rankings]),
            fold_spread([item.pr_auc for item in rankings]),
        )
