"""Evaluace skupin s nezávislým ručním orákulem příkladu A."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from itertools import chain
from typing import TYPE_CHECKING

import pytest

from mediparse.application.model_evaluation import ModelEvaluation
from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.evaluation import (
    DecisionMetrics,
    DiagnosisMetrics,
    RankingMetrics,
)
from mediparse.domain.input_note import InputNote
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.language import Language
from mediparse.domain.split import SharedSplit, Split, SplitConfig
from mediparse.infrastructure.sklearn_metrics import SklearnScorer
from tests.model_support import prediction

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mediparse.domain.evaluation import Prediction


@dataclass
class _FakePredictions:
    items: Sequence[Prediction]

    def read(self) -> tuple[Prediction, ...]:
        return tuple(self.items)


@dataclass
class _FakeTable:
    notes: Sequence[InputNote]

    def read(self) -> tuple[InputNote, ...]:
        return tuple(self.notes)


@dataclass
class _FakeSplitSource:
    split: Split

    def read(self) -> SharedSplit:
        return SharedSplit(SplitConfig(seed=0, folds=len(self.split.folds)), self.split)


@dataclass
class _FakeScorer:
    decisions: list = field(default_factory=list)
    rankings: list = field(default_factory=list)

    def decision(
        self, truth: Sequence[bool], predicted: Sequence[bool]
    ) -> DecisionMetrics:
        self.decisions.append((tuple(truth), tuple(predicted)))
        return DecisionMetrics(0.5, 0.5, 0.5, 0.5)

    def ranking(self, truth: Sequence[bool], scores: Sequence[float]) -> RankingMetrics:
        self.rankings.append((tuple(truth), tuple(scores)))
        return RankingMetrics(0.5, 0.5)


@dataclass
class _FakeSink:
    written: list[Sequence[DiagnosisMetrics]] = field(default_factory=list)

    def write(self, metrics: Sequence[DiagnosisMetrics]) -> None:
        self.written.append(tuple(metrics))


NOTES = tuple(
    InputNote(
        f"{i + 1}-DS-1",
        i + 1,
        Language.EN,
        "syntetický text",
        frozenset({Diagnosis.CKD}) if i % 10 < 5 else frozenset(),
    )
    for i in range(20)
)
SPLIT = Split(
    (frozenset(range(1, 11)), frozenset(range(11, 21))), development=frozenset()
)
SCORES = (
    0.9,
    0.8,
    0.9,
    0.8,
    0.9,
    0.1,
    0.2,
    0.1,
    0.2,
    0.1,
    10.9,
    10.1,
    10.9,
    10.1,
    10.9,
    10.8,
    10.2,
    10.8,
    10.2,
    10.8,
)
ITEMS = tuple(
    replace(
        prediction(
            note.note_id, row_id="r", diagnosis=Diagnosis.CKD, fold=i // 10, score=score
        ),
        predicted=(score > 0.5 if i < 10 else score > 10.5),
    )
    for i, (note, score) in enumerate(zip(NOTES, SCORES, strict=True))
)


def _use_case(
    items: Sequence[Prediction] = ITEMS,
    notes: Sequence[InputNote] = NOTES,
    split: Split = SPLIT,
) -> tuple[ModelEvaluation, _FakeScorer, _FakeSink]:
    scorer, sink = _FakeScorer(), _FakeSink()
    return (
        ModelEvaluation(
            (_FakePredictions(items),),
            _FakeTable(notes),
            _FakeSplitSource(split),
            scorer,
            sink,
        ),
        scorer,
        sink,
    )


def test_example_a_metrics_by_fold_and_pooled() -> None:
    """Příklad A: AUC různých škál se neslévá, rozhodnutí ano."""
    use_case, _, sink = _use_case()
    (result,) = replace(use_case, scorer=SklearnScorer()).run()
    assert (result.test_notes, result.test_positives) == (20, 10)
    assert result.decision.precision == pytest.approx(0.72727273)
    assert result.decision.recall == pytest.approx(0.8)
    assert result.decision.f1 == pytest.approx(0.76190476)
    assert result.decision.accuracy == pytest.approx(0.75)
    assert result.roc_auc.mean == pytest.approx(0.8)
    assert result.roc_auc.sd == pytest.approx(0.28284271)
    assert result.pr_auc.mean == pytest.approx(0.9)
    assert result.pr_auc.sd == pytest.approx(0.14142136)
    assert result.roc_auc.mean != pytest.approx(0.65)
    assert sink.written == [(result,)]


def test_groups_are_sorted_with_sizes() -> None:
    """Řádky a diagnózy mají vlastní metriky v seřazeném pořadí."""
    items = (*[replace(p, row_id="b") for p in ITEMS], *ITEMS)
    use_case, _, sink = _use_case(items)
    result = use_case.run()
    assert [
        (m.row_id, m.diagnosis, m.test_notes, m.test_positives) for m in result
    ] == [("b", Diagnosis.CKD, 20, 10), ("r", Diagnosis.CKD, 20, 10)]
    assert sink.written == [result]


def test_scorer_gets_only_its_group_in_input_order() -> None:
    """Decision dostane skupinu, ranking foldy, vždy ve vstupním pořadí."""
    reversed_items = tuple(reversed(ITEMS))
    other = tuple(replace(p, row_id="a", diagnosis=Diagnosis.DIABETES) for p in ITEMS)
    items = tuple(chain.from_iterable(zip(reversed_items, other, strict=True)))
    notes = tuple(
        replace(
            n,
            labels=n.labels | {Diagnosis.DIABETES}
            if Diagnosis.CKD not in n.labels
            else n.labels,
        )
        for n in NOTES
    )
    use_case, scorer, _ = _use_case(items, notes)
    use_case.run()
    truth = (True,) * 5 + (False,) * 5 + (True,) * 5 + (False,) * 5
    inverse = tuple(not value for value in truth)
    assert scorer.decisions == [
        (inverse, tuple(p.predicted for p in ITEMS)),
        (tuple(reversed(truth)), tuple(p.predicted for p in reversed_items)),
    ]
    assert scorer.rankings == [
        (inverse[:10], SCORES[:10]),
        (inverse[10:], SCORES[10:]),
        (tuple(reversed(truth[:10])), tuple(reversed(SCORES[:10]))),
        (tuple(reversed(truth[10:])), tuple(reversed(SCORES[10:]))),
    ]


@pytest.mark.parametrize(
    ("items", "message"),
    [
        ((), "prázdn"),
        ((*ITEMS, ITEMS[0]), "Opakovaná predikce"),
        (ITEMS[1:], "chybí 1, navíc 0"),
        ((*ITEMS[1:], ITEMS[1]), "Opakovaná predikce"),
    ],
)
def test_invalid_input_is_rejected_before_scoring(
    items: Sequence[Prediction], message: str
) -> None:
    """Prázdný, duplicitní a neúplný vstup se odmítne před výpočtem."""
    use_case, scorer, sink = _use_case(items)
    with pytest.raises(InvalidInputError, match=message):
        use_case.run()
    assert not scorer.decisions
    assert not scorer.rankings
    assert not sink.written


def test_pooled_min_cell_is_enforced() -> None:
    """Devět pozitivních zpráv poruší sloučený práh 10/10."""
    use_case, scorer, sink = _use_case(
        notes=(replace(NOTES[0], labels=frozenset()), *NOTES[1:])
    )
    with pytest.raises(InvalidInputError, match="aspoň 10"):
        use_case.run()
    assert not scorer.decisions
    assert not sink.written


def test_fold_without_positive_is_rejected() -> None:
    """Sloučený práh nepostačí, pokud fold 1 nemá pozitivní pravdu."""
    notes = tuple(
        InputNote(
            f"{i + 1}-DS-1",
            i + 1,
            Language.EN,
            "syntetika",
            frozenset({Diagnosis.CKD}) if i < 10 else frozenset(),
        )
        for i in range(30)
    )
    items = tuple(
        prediction(
            n.note_id, row_id="r", diagnosis=Diagnosis.CKD, fold=int(i >= 20), score=1.0
        )
        for i, n in enumerate(notes)
    )
    split = Split(
        (frozenset(range(1, 21)), frozenset(range(21, 31))), development=frozenset()
    )
    use_case, scorer, sink = _use_case(items, notes, split)
    with pytest.raises(
        InvalidInputError, match=r"Diagnóza ckd, fold 1: 0 pozitivních z 10 zpráv"
    ):
        use_case.run()
    assert not scorer.decisions
    assert not sink.written


def test_predictions_of_all_folds_are_read() -> None:
    """Dva samostatné zdroje příkladu A vstupují do jedné evaluace."""
    use_case, _, _ = _use_case()
    (result,) = replace(
        use_case,
        scorer=SklearnScorer(),
        predictions=(_FakePredictions(ITEMS[:10]), _FakePredictions(ITEMS[10:])),
    ).run()
    assert (result.test_notes, result.test_positives) == (20, 10)
    assert result.roc_auc.mean == pytest.approx(0.8)


def test_invalid_second_group_is_rejected_before_first_score() -> None:
    """První validní skupina se nespočítá před kontrolou další diagnózy."""
    use_case, scorer, sink = _use_case((
        *ITEMS,
        *[replace(p, diagnosis=Diagnosis.PNEUMONIA) for p in ITEMS],
    ))
    with pytest.raises(InvalidInputError, match=r"pneumonia.*aspoň 10"):
        use_case.run()
    assert not scorer.decisions
    assert not scorer.rankings
    assert not sink.written
