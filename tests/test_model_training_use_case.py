"""Trénink pěti diagnóz s ručním orákulem prahu a oddělenými pacienty."""

from __future__ import annotations

from dataclasses import replace
from unittest.mock import Mock

import pytest

from mediparse.application.model_training import ModelTraining
from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.input_note import InputNote
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.language import Language
from mediparse.domain.split import SharedSplit, Split, held_out_patients
from mediparse.infrastructure.sklearn_split import StratifiedGroupFolds
from tests.model_support import parsed_training_config, split_config

NOTES = tuple(
    InputNote(
        f"{i}-DS-1",
        i,
        Language.EN,
        f"syntetický text {i}",
        frozenset(Diagnosis) if i % 2 else frozenset(),
    )
    for i in range(1, 13)
)
SHARED = SharedSplit(
    split_config(),
    Split((frozenset(range(1, 5)), frozenset(range(5, 13))), development=frozenset()),
)


def _use_case(
    notes: tuple[InputNote, ...] = NOTES, shared: SharedSplit = SHARED
) -> tuple[ModelTraining, Mock, Mock, Mock]:
    model = Mock(converged=False, best_epoch=2)
    model.scores.side_effect = lambda texts: {
        d: tuple((0.9, 0.8, 0.3, 0.1)[i % 4] for i in range(len(texts)))
        for d in Diagnosis
    }
    trainer = Mock()
    trainer.fit.return_value = model
    store, sink = Mock(), Mock()
    partitioner = Mock()
    partitioner.partition.return_value = (
        frozenset(range(5, 9)),
        frozenset(range(9, 13)),
    )
    use_case = ModelTraining(
        Mock(read=lambda: notes),
        Mock(read=lambda: shared),
        partitioner,
        trainer,
        store,
        sink,
    )
    return use_case, trainer, store, sink


def test_trains_on_fit_and_selects_manual_threshold_without_refit() -> None:
    """Dva TP ze tří predikcí dávají F1 0,8 a práh 0,3 pro každou diagnózu."""
    use_case, trainer, store, sink = _use_case()
    report = use_case.run(parsed_training_config(validation_parts=2))
    assert trainer.fit.call_count == 1
    fit, labels, validation, validation_labels = trainer.fit.call_args.args
    assert fit == [f"syntetický text {i}" for i in range(9, 13)]
    assert validation == [f"syntetický text {i}" for i in range(5, 9)]
    assert (
        labels
        == validation_labels
        == {d: [True, False, True, False] for d in Diagnosis}
    )
    assert report.thresholds == dict.fromkeys(Diagnosis, 0.3)
    assert (report.train_notes, report.validation_notes, report.test_notes) == (4, 4, 4)
    assert report.best_epoch == 2
    assert report.converged is False
    assert report.split_config == SHARED.config
    assert report.split_sha256 == SHARED.split.sha256()
    thresholds = store.save.call_args.args[1]
    assert all(
        value.value == pytest.approx(0.8) and value.threshold == pytest.approx(0.3)
        for value in thresholds.values()
    )
    predictions = sink.write.call_args.args[0]
    assert len(predictions) == 20
    assert {(p.note_id, p.diagnosis) for p in predictions} == {
        (n.note_id, d) for n in NOTES[:4] for d in Diagnosis
    }
    assert all(p.predicted == (p.score >= 0.3) for p in predictions)


def test_inner_patients_match_shared_partition_and_exclude_development() -> None:
    """Trenér vidí právě fit a vnitřní validaci, nikdy test ani vývoj."""
    development = InputNote(
        "13-DS-1", 13, Language.EN, "syntetický vývoj", frozenset(Diagnosis)
    )
    shared = replace(SHARED, split=replace(SHARED.split, development=frozenset({13})))
    use_case, trainer, _, _ = _use_case((*NOTES, development), shared)
    use_case = replace(use_case, partitioner=StratifiedGroupFolds())
    held = held_out_patients(NOTES[4:], 2, 0, StratifiedGroupFolds.partition)
    use_case.run(parsed_training_config(validation_parts=2))
    fit, _, validation, _ = trainer.fit.call_args.args
    assert set(validation) == {n.text for n in NOTES[4:] if n.subject_id in held}
    assert set(fit) == {n.text for n in NOTES[4:] if n.subject_id not in held}
    assert set(fit + validation).isdisjoint(n.text for n in (*NOTES[:4], development))


@pytest.mark.parametrize("part", [range(5, 9), range(9, 13), range(1, 13)])
def test_missing_class_stops_before_fit_and_save(part: range) -> None:
    """Bez pozitivních pacientů v libovolné části se nesmí začít trénink."""
    notes = tuple(
        replace(n, labels=n.labels - {Diagnosis.CKD}) if n.subject_id in part else n
        for n in NOTES
    )
    use_case, trainer, store, sink = _use_case(notes)
    with pytest.raises(InvalidInputError, match="ckd"):
        use_case.run(parsed_training_config(validation_parts=2))
    trainer.fit.assert_not_called()
    store.save.assert_not_called()
    sink.write.assert_not_called()


@pytest.mark.parametrize("fold", [2, 7])
def test_fold_out_of_range_stops_before_saving(fold: int) -> None:
    """Neplatný fold nesmí vytvořit výstupy."""
    use_case, trainer, store, _ = _use_case()
    with pytest.raises(InvalidInputError, match="neexistuje"):
        use_case.run(parsed_training_config(fold=fold))
    trainer.fit.assert_not_called()
    store.save.assert_not_called()


def test_subject_outside_split_stops_before_saving() -> None:
    """Pacient mimo split se odmítne před tréninkem."""
    foreign = InputNote("13-DS-1", 13, Language.EN, "syntetický cizí", frozenset())
    use_case, trainer, _, _ = _use_case((*NOTES, foreign))
    with pytest.raises(InvalidInputError, match="Pacienti mimo split"):
        use_case.run(parsed_training_config())
    trainer.fit.assert_not_called()
