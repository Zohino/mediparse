"""Adaptér splitu scikit-learn: pacienti po foldech stratifikovaní podle třídy."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import pytest
from hypothesis import given
from hypothesis import strategies as st

from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.input_note import InputNote
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.language import Language
from mediparse.domain.split import held_out_patients, patient_parts, strata
from mediparse.infrastructure.sklearn_split import (
    StratifiedGroupFolds,
    holdout_mask,
    threshold_splits,
)
from tests.model_support import separable_notes

if TYPE_CHECKING:
    from collections.abc import Sequence


FOLDS: Final = 3
SEEDS: Final = range(10)
IMBALANCED_PATIENTS: Final = 30
POSITIVE_PATIENTS: Final = 6
EXPECTED_POSITIVES: Final = POSITIVE_PATIENTS // FOLDS
assert POSITIVE_PATIENTS % FOLDS == 0


def _imbalanced_notes() -> list[InputNote]:
    """Třicet pacientů, každý pátý s diabetem, 1 až 4 zprávy nepravidelně.

    Returns:
        Zprávy po pacientech v pořadí pacientů.
    """
    notes = []
    for patient in range(1, IMBALANCED_PATIENTS + 1):
        labels = frozenset({Diagnosis.DIABETES} if patient % 5 == 0 else ())
        notes.extend(
            InputNote(f"{patient}-DS-{visit}", patient, Language.EN, "text", labels)
            for visit in range(1 + (patient * 7) % 4)
        )
    return notes


def _partition(
    notes: Sequence[InputNote], *, parts: int, seed: int
) -> tuple[frozenset[int], ...]:
    return StratifiedGroupFolds().partition(
        [note.subject_id for note in notes],
        strata(notes, parts),
        parts,
        seed,
    )


@pytest.mark.parametrize(
    "notes",
    [separable_notes(12), _imbalanced_notes()],
    ids=["alternating", "imbalanced"],
)
def test_every_patient_is_in_exactly_one_fold(notes: list[InputNote]) -> None:
    """Foldy se nepřekrývají, dají všechny pacienty a je jich tolik, kolik se chtělo."""
    parts = _partition(notes, parts=FOLDS, seed=0)

    patients = [subject for fold in parts for subject in fold]
    assert len(parts) == FOLDS
    assert len(patients) == len(set(patients))
    assert all(parts)
    assert set(patients) == {note.subject_id for note in notes}


def test_split_is_deterministic_for_seed() -> None:
    """Stejný seed dá stejný split a některý jiný seed jiný."""
    notes = separable_notes(12)

    first = _partition(notes, parts=2, seed=3)

    assert _partition(notes, parts=2, seed=3) == first
    assert any(_partition(notes, parts=2, seed=seed) != first for seed in range(4, 12))


@pytest.mark.parametrize("seed", SEEDS)
def test_positive_patients_are_spread_evenly_over_folds(seed: int) -> None:
    """Šest pozitivních pacientů je ve třech foldech po dvou, což náhodné dělení nesplní."""
    notes = _imbalanced_notes()
    positive = {note.subject_id for note in notes if note.labels}

    parts = _partition(notes, parts=FOLDS, seed=seed)

    assert [len(fold & positive) for fold in parts] == [EXPECTED_POSITIVES] * FOLDS


def test_rare_combination_does_not_warn() -> None:
    """Vzácná kombinace diagnóz se sloučí a sklearn nevaruje (varování jsou v testech chyba)."""
    notes = [
        InputNote(f"{patient}-DS-0", patient, Language.EN, "text", frozenset(labels))
        for patient, labels in enumerate(
            [{Diagnosis.DIABETES}] * 6
            + [{Diagnosis.CKD}] * 6
            + [set()] * 6
            + [{Diagnosis.COPD, Diagnosis.CKD}],
            start=1,
        )
    ]

    parts = _partition(notes, parts=FOLDS, seed=0)

    assert sum(len(fold) for fold in parts) == len(notes)


@st.composite
def _patient_labels(draw: st.DrawFn) -> tuple[list[int], list[bool], int]:
    folds = draw(st.integers(2, 4))
    labels = draw(st.lists(st.booleans(), min_size=2 * folds, max_size=30))
    labels[: 2 * folds] = [False, True] * folds
    visits = draw(
        st.lists(st.integers(1, 4), min_size=len(labels), max_size=len(labels))
    )
    rows = [
        (subject, label)
        for subject, (label, count) in enumerate(zip(labels, visits, strict=True))
        for _ in range(count)
    ]
    rows = list(draw(st.permutations(rows)))
    return [subject for subject, _ in rows], [label for _, label in rows], folds


@given(_patient_labels())
def test_threshold_splits_separate_patients_and_cover_every_index_once(
    corpus: tuple[list[int], list[bool], int],
) -> None:
    """Žádný pacient nepřekročí hranici a každý index je právě jednou v testu."""
    subjects, labels, folds = corpus
    splits = threshold_splits(labels, subjects, folds, 7)
    tested = []
    for train, test in splits:
        assert {subjects[i] for i in train}.isdisjoint(subjects[i] for i in test)
        assert sorted([*train, *test]) == list(range(len(subjects)))
        tested.extend(test)
    assert len(splits) == folds
    assert sorted(tested) == list(range(len(subjects)))


def test_holdout_mask_separates_patients() -> None:
    """Dvě zprávy pacienta zůstávají spolu a odloží se třetina pacientů."""
    patients = {note.subject_id: note for note in separable_notes(30)}
    notes = [note for note in patients.values() for _ in range(2)]
    stop = holdout_mask(notes, 3, 7)
    held = {
        note.subject_id for note, selected in zip(notes, stop, strict=True) if selected
    }
    fit = {
        note.subject_id
        for note, selected in zip(notes, stop, strict=True)
        if not selected
    }
    assert stop.dtype == bool
    assert held.isdisjoint(fit)
    assert held | fit == {note.subject_id for note in notes}
    assert len(held) == 10


def test_holdout_mask_refuses_too_few_patients() -> None:
    """Dva pacienti nemohou tvořit tři části."""
    with pytest.raises(InvalidInputError, match="Pacientů je 2"):
        holdout_mask(separable_notes(2), 3, 7)


@given(seed=st.integers(0, 2**32 - 1))
def test_holdout_mask_repeats_for_seed(seed: int) -> None:
    """Stejný seed opakuje výběr pacientů odložené části."""
    notes = separable_notes(30)
    assert (holdout_mask(notes, 3, seed) == holdout_mask(notes, 3, seed)).all()


def test_holdout_mask_changes_with_seed() -> None:
    """Seed ovlivňuje výběr odložených pacientů."""
    notes = separable_notes(30)
    first = holdout_mask(notes, 3, 0)
    assert any((first != holdout_mask(notes, 3, seed)).any() for seed in range(1, 10))


@pytest.mark.parametrize(("seed", "expected"), [(7, {2, 7, 10, 11}), (19, {2, 7, 11})])
def test_held_out_patients_golden(seed: int, expected: set[int]) -> None:
    """Odložená část zachovává zlaté výsledky před refaktorem."""
    notes = separable_notes(12)
    assert held_out_patients(notes, 3, seed, StratifiedGroupFolds.partition) == expected


@given(corpus=_patient_labels(), seed=st.integers(0, 2**32 - 1))
def test_patient_parts_preserve_whole_patients(
    corpus: tuple[list[int], list[bool], int], seed: int
) -> None:
    """Části pokryjí pacienty právě jednou a maska drží všechny jejich zprávy."""
    raw_subjects, labels, count = corpus
    subjects = [subject + 1 for subject in raw_subjects]
    notes = [
        InputNote(
            f"{subject}-DS-{i}",
            subject,
            Language.EN,
            "text",
            frozenset({Diagnosis.DIABETES} if label else ()),
        )
        for i, (subject, label) in enumerate(zip(subjects, labels, strict=True))
    ]
    parts = patient_parts(notes, count, seed, StratifiedGroupFolds.partition)
    assert len(parts) == count
    assert all(parts)
    assert set().union(*parts) == set(subjects)
    assert sum(map(len, parts)) == len(set(subjects))
    assert patient_parts(notes, count, seed, StratifiedGroupFolds.partition) == parts
    held = held_out_patients(notes, count, seed, StratifiedGroupFolds.partition)
    assert held == parts[0]
    assert holdout_mask(notes, count, seed).tolist() == [
        subject in held for subject in subjects
    ]


def test_held_out_patients_rejects_fewer_patients_than_parts() -> None:
    """Dělení potřebuje alespoň jednoho pacienta na část."""
    with pytest.raises(InvalidInputError, match="Pacientů je 2"):
        held_out_patients(separable_notes(2), 3, 7, StratifiedGroupFolds.partition)
