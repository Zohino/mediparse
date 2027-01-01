"""Trénink pěti diagnóz s ručním orákulem prahu a oddělenými pacienty."""

from __future__ import annotations

from dataclasses import replace

import pytest

from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.input_note import InputNote
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.language import Language
from mediparse.domain.split import held_out_patients
from mediparse.infrastructure.sklearn_split import StratifiedGroupFolds
from tests.model_support import parsed_training_config
from tests.training_validation_support import (
    CUTOFFS,
    NOTES,
    SCORES,
    SHARED,
    training_step,
)


def test_trains_on_fit_and_selects_manual_threshold_without_refit() -> None:
    """Diabetes i CKD mají F1 0,8 při 0,3; COPD, pneumonie a FS mají jiné prahy."""
    use_case, trainer, store, sink = training_step()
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
    assert (report.fit_notes, report.validation_notes, report.test_notes) == (4, 4, 4)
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
    use_case, trainer, _, _ = training_step((*NOTES, development), shared)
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
    use_case, trainer, store, sink = training_step(notes)
    with pytest.raises(InvalidInputError, match="ckd"):
        use_case.run(parsed_training_config(validation_parts=2))
    trainer.fit.assert_not_called()
    store.save.assert_not_called()
    sink.write.assert_not_called()


@pytest.mark.parametrize("fold", [2, 7])
def test_fold_out_of_range_stops_before_saving(fold: int) -> None:
    """Neplatný fold nesmí vytvořit výstupy."""
    use_case, trainer, store, _ = training_step()
    with pytest.raises(InvalidInputError, match="neexistuje"):
        use_case.run(parsed_training_config(fold=fold))
    trainer.fit.assert_not_called()
    store.save.assert_not_called()


def test_subject_outside_split_stops_before_saving() -> None:
    """Pacient mimo split se odmítne před tréninkem."""
    foreign = InputNote("13-DS-1", 13, Language.EN, "syntetický cizí", frozenset())
    use_case, trainer, _, _ = training_step((*NOTES, foreign))
    with pytest.raises(InvalidInputError, match="Pacienti mimo split"):
        use_case.run(parsed_training_config())
    trainer.fit.assert_not_called()


def test_one_positive_patient_in_each_inner_part_is_sufficient() -> None:
    """Právě jeden pozitivní pacient CKD ve fitu i validaci je platná hranice."""
    notes = tuple(
        replace(n, labels=n.labels - {Diagnosis.CKD}) if n.subject_id in {8, 12} else n
        for n in NOTES
    )
    use_case, trainer, store, sink = training_step(notes)
    use_case.run(parsed_training_config(validation_parts=2))
    _, fit_labels, _, validation_labels = trainer.fit.call_args.args
    assert sum(fit_labels[Diagnosis.CKD]) == sum(validation_labels[Diagnosis.CKD]) == 1
    store.save.assert_called_once()
    sink.write.assert_called_once()


@pytest.mark.parametrize("short", ["one", "all"])
def test_short_scores_stop_before_save(short: str) -> None:
    """Chybějící skóre jedné i všech diagnóz nesmí tiše zkrátit predikce."""
    use_case, trainer, store, sink = training_step()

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
