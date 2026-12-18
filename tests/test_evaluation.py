"""Doména evaluace: invariant predikce, jedinečnost klíče, úplnost foldů a obě třídy pravdy."""

from __future__ import annotations

from dataclasses import replace

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.evaluation import (
    Prediction,
    classify_scores,
    ensure_both_classes,
    ensure_complete_folds,
    ensure_min_cell,
    ensure_unique_keys,
    fold_spread,
    macro_f1,
    truth_of,
)
from mediparse.domain.input_note import InputNote
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.language import Language
from mediparse.domain.note import NoteSubjectMismatchError, note_id
from mediparse.domain.split import Split
from tests.manifest_support import METRIC_ROWS
from tests.model_support import prediction

LABELED_NOTES = (
    InputNote("1-DS-1", 1, Language.EN, "text", frozenset({Diagnosis.DIABETES})),
    InputNote("2-DS-1", 2, Language.EN, "text", frozenset()),
    InputNote("3-DS-1", 3, Language.EN, "text", frozenset({Diagnosis.CKD})),
)


def test_truth_of_uses_labels_in_prediction_order() -> None:
    """Pravda závisí jen na labelech dané diagnózy a zachovává pořadí predikcí."""
    items = [
        prediction("2-DS-1", score=1.0),
        prediction("1-DS-1", score=-1.0),
        prediction("3-DS-1", score=1.0),
        prediction("3-DS-1", score=-1.0, diagnosis=Diagnosis.CKD),
        prediction("1-DS-1", score=1.0, diagnosis=Diagnosis.CKD),
    ]

    assert truth_of(items, LABELED_NOTES) == (False, True, False, True, False)


def test_truth_of_missing_note_is_invalid_input_without_identifiers() -> None:
    """Chybějící zpráva skončí doménovou chybou s počtem, bez identifikátorů."""
    with pytest.raises(InvalidInputError) as raised:
        truth_of([prediction("9-DS-1", score=1.0)], LABELED_NOTES)

    assert str(raised.value) == "Počet predikcí bez zprávy ve vstupní tabulce: 1."


@pytest.mark.parametrize("truth", [[True] + [False] * 9, [False] + [True] * 9])
def test_mixed_truth_passes(truth: list[bool]) -> None:
    """Právě jedna zpráva kterékoli třídy ve foldu postačí."""
    ensure_both_classes(Diagnosis.CKD, 0, truth)


@given(positives=st.integers(0, 30), negatives=st.integers(0, 30))
@example(positives=9, negatives=10)
@example(positives=10, negatives=9)
@example(positives=10, negatives=10)
def test_min_cell_needs_ten_notes_in_each_class(positives: int, negatives: int) -> None:
    """Pravidlo stability je 10 zpráv v obou třídách; chyba nese diagnózu a oba počty."""
    truth = [True] * positives + [False] * negatives

    if positives >= 10 and negatives >= 10:
        ensure_min_cell(Diagnosis.CKD, truth)
    else:
        with pytest.raises(
            InvalidInputError,
            match=rf"ckd: {positives} pozitivních a {negatives} negativních zpráv",
        ):
            ensure_min_cell(Diagnosis.CKD, truth)


@pytest.mark.parametrize("truth", [[True, True], [False, False, False], []])
def test_single_class_is_rejected(truth: list[bool]) -> None:
    """Samé True, samé False i prázdná pravda skončí InvalidInputError s diagnózou."""
    with pytest.raises(InvalidInputError, match="ckd"):
        ensure_both_classes(Diagnosis.CKD, 0, truth)


def test_unique_keys_pass() -> None:
    """Jiná zpráva, diagnóza nebo řádek matice tvoří jiný klíč."""
    ensure_unique_keys([
        prediction("1-DS-1", score=1.0),
        prediction("1-DS-2", score=1.0),
        prediction("1-DS-1", score=1.0, diagnosis=Diagnosis.CKD),
        prediction("1-DS-1", score=1.0, row_id="other"),
    ])


def test_duplicate_key_is_rejected_without_note_id() -> None:
    """Opakovaný (row_id, note_id, diagnosis) je InvalidInputError s řádkem bez note_id."""
    with pytest.raises(
        InvalidInputError, match="řádek row, diagnóza diabetes"
    ) as raised:
        ensure_unique_keys([
            prediction("90000001-DS-1", score=1.0),
            prediction("90000001-DS-1", score=1.0),
        ])

    assert "90000001" not in str(raised.value)


def test_same_note_in_two_folds_is_rejected() -> None:
    """Zpráva ve dvou foldech by se ve sloučené metrice započetla dvakrát."""
    with pytest.raises(InvalidInputError, match="Opakovaná predikce"):
        ensure_unique_keys([
            prediction("1-DS-1", score=1.0, fold=0),
            prediction("1-DS-1", score=1.0, fold=1),
        ])


def test_prediction_of_another_subjects_note_is_rejected() -> None:
    """Predikci s note_id jiného pacienta než subject_id nejde vytvořit."""
    with pytest.raises(NoteSubjectMismatchError):
        Prediction("row", 0, "1-DS-1", 2, Diagnosis.CKD, predicted=True, score=1.0)


SPLIT = Split(
    (frozenset({1, 2}), frozenset({3}), frozenset({4})), development=frozenset()
)
NOTES = tuple(
    InputNote(note_id(subject, order), subject, Language.EN, "text", frozenset())
    for subject, order in [(1, 1), (1, 2), (2, 1), (3, 1), (4, 1)]
)
FOLD_0 = ("1-DS-1", "1-DS-2", "2-DS-1")


def _fold(
    notes: tuple[str, ...],
    fold: int = 0,
    row_id: str = "row",
    diagnosis: Diagnosis = Diagnosis.DIABETES,
) -> list[Prediction]:
    return [
        prediction(name, score=1.0, fold=fold, row_id=row_id, diagnosis=diagnosis)
        for name in notes
    ]


def test_exact_coverage_of_folds_rows_and_diagnoses_passes() -> None:
    """Každá skupina (řádek, diagnóza, fold) pokrývá přesně test svého foldu."""
    predictions = [
        item
        for row_id in ("a", "b")
        for diagnosis in (Diagnosis.DIABETES, Diagnosis.CKD)
        for item in (
            *_fold(FOLD_0, 0, row_id, diagnosis),
            *_fold(("3-DS-1",), 1, row_id, diagnosis),
            *_fold(("4-DS-1",), 2, row_id, diagnosis),
        )
    ]

    ensure_complete_folds(predictions, NOTES, SPLIT)


def test_missing_fold_is_rejected() -> None:
    """Druhý fold splitu nesmí chybět."""
    with pytest.raises(InvalidInputError, match=r"chybí foldy 1\b"):
        ensure_complete_folds(
            _fold(FOLD_0, row_id="r", diagnosis=Diagnosis.CKD),
            NOTES[:4],
            Split(SPLIT.folds[:2], development=frozenset()),
        )


def test_missing_fold_of_one_diagnosis_is_rejected() -> None:
    """Úplná první diagnóza nesmí zakrýt chybějící fold druhé."""
    items = (
        *_fold(FOLD_0),
        *_fold(("3-DS-1",), 1),
        *_fold(("4-DS-1",), 2),
        *_fold(FOLD_0, diagnosis=Diagnosis.CKD),
    )
    with pytest.raises(InvalidInputError, match="ckd, chybí foldy 1, 2"):
        ensure_complete_folds(items, NOTES, SPLIT)


def test_incomplete_fold_message_has_no_patient() -> None:
    """Hláška neprozrazuje identifikátor syntetického pacienta."""
    note = InputNote("90000001-DS-1", 90000001, Language.EN, "syntetika", frozenset())
    with pytest.raises(InvalidInputError) as raised:
        ensure_complete_folds(
            [prediction(note.note_id, score=1.0)],
            [note],
            Split((frozenset({90000001}), frozenset({2})), development=frozenset()),
        )
    assert "90000001" not in str(raised.value)


def test_missing_note_is_rejected_with_count_only() -> None:
    """Chybějící testovací zpráva je chyba s počtem a bez note_id."""
    with pytest.raises(
        InvalidInputError,
        match=r"řádek row, diagnóza diabetes, fold 0.*chybí 1, navíc 0",
    ) as raised:
        ensure_complete_folds(_fold(FOLD_0[:2]), NOTES, SPLIT)

    assert "DS" not in str(raised.value)


def test_note_of_another_fold_is_rejected_as_extra() -> None:
    """Zpráva testu jiného foldu je navíc."""
    with pytest.raises(InvalidInputError, match="chybí 0, navíc 1"):
        ensure_complete_folds(_fold((*FOLD_0, "3-DS-1")), NOTES, SPLIT)


def test_swapped_note_of_same_count_is_rejected() -> None:
    """Výměna jedné zprávy za cizí zachová počet, ale ne množinu."""
    with pytest.raises(InvalidInputError, match="chybí 1, navíc 1"):
        ensure_complete_folds(_fold(("1-DS-1", "1-DS-2", "3-DS-1")), NOTES, SPLIT)


def test_fold_out_of_range_is_rejected() -> None:
    """Fold mimo rozsah splitu odmítne holdout."""
    with pytest.raises(InvalidInputError, match="Fold 5 neexistuje"):
        ensure_complete_folds(_fold(FOLD_0, fold=5), NOTES, SPLIT)


def test_note_of_subject_outside_split_is_rejected() -> None:
    """Zpráva pacienta mimo split se odmítne už při vyhledání testu foldu."""
    stranger = InputNote("9-DS-1", 9, Language.EN, "text", frozenset())

    with pytest.raises(InvalidInputError, match="mimo split"):
        ensure_complete_folds(_fold(FOLD_0), (*NOTES, stranger), SPLIT)


def test_classify_scores_includes_threshold_boundary() -> None:
    """Práh 0,3 zahrnuje rovnost a odmítá 0,29."""
    thresholds = {d: 0.3 + i for i, d in enumerate(Diagnosis)}
    actual = classify_scores(
        {d: [value, value - 0.01] for d, value in thresholds.items()},
        thresholds,
    )
    assert all(actual[0][d].predicted and not actual[1][d].predicted for d in Diagnosis)


@pytest.mark.parametrize(
    ("incomplete", "error", "message"),
    [("scores", ValueError, "shorter"), ("thresholds", KeyError, "ckd")],
)
def test_classify_scores_rejects_incomplete_inputs(
    incomplete: str, error: type[Exception], message: str
) -> None:
    """Kratší sloupec i chybějící práh diagnózy zabrání klasifikaci dávky."""
    scores = {diagnosis: [0.3, 0.29] for diagnosis in Diagnosis}
    thresholds = dict.fromkeys(Diagnosis, 0.3)
    if incomplete == "scores":
        scores[Diagnosis.CKD] = [0.3]
    else:
        del thresholds[Diagnosis.CKD]
    with pytest.raises(error, match=message):
        classify_scores(scores, thresholds)


def test_fold_spread_is_sample_sd() -> None:
    """Výběrová SD příkladu A má jmenovatel n-1."""
    result = fold_spread([1.0, 0.6])
    assert result.mean == pytest.approx(0.8)
    assert result.sd == pytest.approx(0.28284271)


def test_fold_spread_needs_two_folds() -> None:
    """Jediný fold nemá výběrovou SD."""
    with pytest.raises(InvalidInputError, match="Souhrn potřebuje aspoň dva foldy"):
        fold_spread([0.7])


def test_macro_f1_requires_each_diagnosis_once() -> None:
    """Průměr pěti F1 je 0,8; neúplná či opakovaná diagnóza se odmítne."""
    metrics = tuple(
        replace(
            METRIC_ROWS[0], diagnosis=d, decision=replace(METRIC_ROWS[0].decision, f1=f)
        )
        for d, f in zip(Diagnosis, [0.8, 0.9, 0.7, 0.6, 1.0], strict=True)
    )
    assert macro_f1(metrics) == pytest.approx(0.8)
    for invalid in (metrics[:4], (*metrics[:4], metrics[0])):
        with pytest.raises(
            InvalidInputError,
            match="Macro-F1 vyžaduje každou z pěti diagnóz právě jednou",
        ):
            macro_f1(invalid)
