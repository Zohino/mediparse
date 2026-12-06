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
from mediparse.domain.scoring_model import FittedBranch
from mediparse.domain.split import SharedSplit, Split, held_out_patients
from mediparse.infrastructure.sklearn_split import StratifiedGroupFolds
from tests.model_support import diagnosis_notes, parsed_training_config, split_config

NOTES = diagnosis_notes(
    tuple(
        InputNote(
            f"{i}-DS-1",
            i,
            Language.EN,
            f"syntetický text {i}",
            frozenset({Diagnosis.DIABETES}) if i % 2 else frozenset(),
        )
        for i in range(1, 13)
    )
)
SCORES = {
    Diagnosis.DIABETES: (0.9, 0.8, 0.3, 0.1),
    Diagnosis.COPD: (0.7, 0.2, 0.1, 0.6),
    Diagnosis.CKD: (0.1, 0.3, 0.8, 0.9),
    Diagnosis.PNEUMONIA: (0.2, 0.1, 0.8, 0.7),
    Diagnosis.ATRIAL_FIBRILLATION: (0.1, 0.5, 0.3, 0.2),
}
CUTOFFS = dict(zip(Diagnosis, (0.3, 0.6, 0.3, 0.7, 0.5), strict=True))

SHARED = SharedSplit(
    split_config(),
    Split((frozenset(range(1, 5)), frozenset(range(5, 13))), development=frozenset()),
)


def _use_case(
    notes: tuple[InputNote, ...] = NOTES, shared: SharedSplit = SHARED
) -> tuple[ModelTraining, Mock, Mock, Mock]:
    model = Mock(converged=False, best_epoch=2)
    model.scores.side_effect = lambda texts: {
        d: tuple(SCORES[d][i % 4] for i in range(len(texts))) for d in Diagnosis
    }
    trainer = Mock()
    trainer.fit.return_value = FittedBranch(model, converged=False, best_epoch=2)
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
    """Diabetes i CKD mají F1 0,8 při 0,3; COPD, pneumonie a FS mají jiné prahy."""
    use_case, trainer, store, sink = _use_case()
    report = use_case.run(parsed_training_config(validation_parts=2))
    assert trainer.fit.call_count == 1
    fit, labels, validation, validation_labels = trainer.fit.call_args.args
    assert fit == [f"syntetický text {i}" for i in range(9, 13)]
    assert validation == [f"syntetický text {i}" for i in range(5, 9)]
    assert validation_labels == {
        Diagnosis.DIABETES: [True, False, True, False],
        Diagnosis.COPD: [True, False, False, True],
        Diagnosis.CKD: [False, True, False, True],
        Diagnosis.PNEUMONIA: [False, False, True, True],
        Diagnosis.ATRIAL_FIBRILLATION: [False, True, False, False],
    }
    assert labels[Diagnosis.ATRIAL_FIBRILLATION] == [True, False, False, True]
    assert report.thresholds == CUTOFFS
    assert (report.train_notes, report.validation_notes, report.test_notes) == (4, 4, 4)
    assert report.best_epoch == 2
    assert report.converged is False
    assert report.split_config == SHARED.config
    assert report.split_sha256 == SHARED.split.sha256()
    thresholds = store.save.call_args.args[1]
    assert thresholds == CUTOFFS
    predictions = sink.write.call_args.args[0]
    assert len(predictions) == 20
    assert {(p.note_id, p.diagnosis) for p in predictions} == {
        (n.note_id, d) for n in NOTES[:4] for d in Diagnosis
    }
    assert all(
        p.score == SCORES[p.diagnosis][i // 5] for i, p in enumerate(predictions)
    )
    assert all(p.predicted == (p.score >= CUTOFFS[p.diagnosis]) for p in predictions)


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


def test_one_positive_patient_in_each_inner_part_is_sufficient() -> None:
    """Právě jeden pozitivní pacient CKD ve fitu i validaci je platná hranice."""
    notes = tuple(
        replace(n, labels=n.labels - {Diagnosis.CKD}) if n.subject_id in {8, 12} else n
        for n in NOTES
    )
    use_case, trainer, store, sink = _use_case(notes)
    use_case.run(parsed_training_config(validation_parts=2))
    _, fit_labels, _, validation_labels = trainer.fit.call_args.args
    assert sum(fit_labels[Diagnosis.CKD]) == sum(validation_labels[Diagnosis.CKD]) == 1
    store.save.assert_called_once()
    sink.write.assert_called_once()


@pytest.mark.parametrize("short", ["one", "all"])
def test_short_scores_stop_before_save(short: str) -> None:
    """Chybějící skóre jedné i všech diagnóz nesmí tiše zkrátit predikce."""
    use_case, trainer, store, sink = _use_case()

    def scores(texts: list[str]) -> dict[Diagnosis, tuple[float, ...]]:
        result: dict[Diagnosis, tuple[float, ...]] = {d: SCORES[d] for d in Diagnosis}
        if texts == [n.text for n in NOTES[:4]]:
            for diagnosis in Diagnosis if short == "all" else (Diagnosis.CKD,):
                result[diagnosis] = result[diagnosis][:-1]
        return result

    trainer.fit.return_value.model.scores.side_effect = scores
    with pytest.raises(ValueError, match="zip"):
        use_case.run(parsed_training_config(validation_parts=2))
    store.save.assert_not_called()
    sink.write.assert_not_called()
