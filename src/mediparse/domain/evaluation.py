"""Evaluace: predikce zpráv, jejich skóre a metriky na diagnózu a řádek matice."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from statistics import mean, stdev
from typing import TYPE_CHECKING, Final

from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.min_cell import MIN_CELL, below_min_cell
from mediparse.domain.note import ensure_note_of_subject
from mediparse.domain.tuning import predicts_at_threshold

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from mediparse.domain.identity import RowId, SubjectId
    from mediparse.domain.input_note import InputNote
    from mediparse.domain.split import Split


MIN_FOLDS: Final = 2


@dataclass(frozen=True)
class Classification:
    """Výstup klasifikátoru pro jeden text: label a rozhodovací skóre."""

    predicted: bool
    score: float


@dataclass(frozen=True)
class Prediction:
    """Predikce jedné diagnózy pro jednu testovací zprávu řádku matice."""

    row_id: RowId
    fold: int
    note_id: str
    subject_id: SubjectId
    diagnosis: Diagnosis
    predicted: bool
    score: float

    def __post_init__(self) -> None:
        """Ověří, že note_id patří pacientovi predikce, aby párování po pacientech sedělo.

        Raises:
            InvalidNoteIdError: Note_id je mimo skladbu MIMIC-IV-Note.
            NoteSubjectMismatchError: Note_id patří jinému pacientovi než ``subject_id``.
        """
        ensure_note_of_subject(self.note_id, self.subject_id)


@dataclass(frozen=True)
class DecisionMetrics:
    """Held-out metriky binárního klasifikátoru pro pozitivní třídu."""

    precision: float
    recall: float
    f1: float
    accuracy: float


@dataclass(frozen=True)
class RankingMetrics:
    """Metriky pořadí skóre jednoho modelu."""

    roc_auc: float
    pr_auc: float


@dataclass(frozen=True)
class FoldSpread:
    """Průměr a výběrová směrodatná odchylka přes foldy."""

    mean: float
    sd: float


def fold_spread(values: Sequence[float]) -> FoldSpread:
    """Shrne aspoň dva foldy průměrem a výběrovou SD.

    Returns:
        Souhrn hodnot foldů.

    Raises:
        InvalidInputError: Méně než dva foldy.
    """
    if len(values) < MIN_FOLDS:
        msg = "Souhrn potřebuje aspoň dva foldy."
        raise InvalidInputError(msg)
    return FoldSpread(mean(values), stdev(values))


@dataclass(frozen=True)
class DiagnosisMetrics:
    """Metriky jedné diagnózy na jednom řádku matice s velikostí testu."""

    row_id: RowId
    diagnosis: Diagnosis
    test_notes: int
    test_positives: int
    decision: DecisionMetrics
    roc_auc: FoldSpread
    pr_auc: FoldSpread


def ensure_both_classes(diagnosis: Diagnosis, fold: int, truth: Sequence[bool]) -> None:
    """Ověří, že pravda diagnózy obsahuje pozitivní i negativní zprávu.

    Args:
        diagnosis: Diagnóza, pro kterou se počítají metriky.
        fold: Index testovacího foldu.
        truth: Pravda testovacích zpráv.

    Raises:
        InvalidInputError: Pravda má jedinou třídu, AUC by nebyla definovaná.
    """
    positives = sum(truth)
    if 0 < positives < len(truth):
        return
    msg = (
        f"Diagnóza {diagnosis}, fold {fold}: {positives} pozitivních z {len(truth)} zpráv, "
        "metriky potřebují obě třídy."
    )
    raise InvalidInputError(msg)


def ensure_min_cell(diagnosis: Diagnosis, truth: Sequence[bool]) -> None:
    """Ověří minimální počet pozitivních i negativních zpráv pro stabilní metriky.

    Args:
        diagnosis: Diagnóza, pro kterou se počítají metriky.
        truth: Pravda testovacích zpráv.

    Raises:
        InvalidInputError: Některá třída obsahuje méně než ``MIN_CELL`` zpráv.
    """
    positives = sum(truth)
    negatives = len(truth) - positives
    if below_min_cell(positives, len(truth)):
        msg = (
            f"Diagnóza {diagnosis}: {positives} pozitivních a {negatives} negativních "
            f"zpráv, metriky potřebují v každé třídě aspoň {MIN_CELL}."
        )
        raise InvalidInputError(msg)


def ensure_unique_keys(predictions: Sequence[Prediction]) -> None:
    """Ověří, že klíč (row_id, note_id, diagnóza) se v predikcích neopakuje.

    Fold v klíči není: evaluace foldy slévá a zpráva ve dvou foldech by se započetla
    dvakrát.

    Args:
        predictions: Predikce ke zpracování.

    Raises:
        InvalidInputError: Některý klíč se opakuje.
    """
    seen: set[tuple[str, str, Diagnosis]] = set()
    for item in predictions:
        key = (item.row_id, item.note_id, item.diagnosis)
        if key in seen:
            # note_id nese subject_id pacienta MIMIC; hláška ani log ho nesmí nést.
            msg = (
                f"Opakovaná predikce zprávy: řádek {item.row_id}, "
                f"diagnóza {item.diagnosis}."
            )
            raise InvalidInputError(msg)
        seen.add(key)


def ensure_complete_folds(
    predictions: Sequence[Prediction], notes: Sequence[InputNote], split: Split
) -> None:
    """Ověří, že predikce každého foldu pokrývají přesně testovací zprávy foldu.

    Kontroluje i přítomnost všech foldů každého řádku a diagnózy.
    Duplicitu klíče nevidí (množina ji sloučí), proto má běžet po
    ``ensure_unique_keys``.

    Args:
        predictions: Predikce ke zpracování.
        notes: Zprávy korpusu, jejichž pacienti jsou všichni ve splitu.
        split: Split, který určuje test každého foldu.

    Raises:
        InvalidInputError: Skupina (řádek, diagnóza, fold) nemá zprávu testu foldu
            nebo má cizí; skupině (řádek, diagnóza) chybí fold splitu; fold je mimo
            rozsah splitu nebo zpráva pacienta mimo split.
    """
    predicted: defaultdict[tuple[str, Diagnosis, int], set[str]] = defaultdict(set)
    for item in predictions:
        predicted[item.row_id, item.diagnosis, item.fold].add(item.note_id)
    expected: dict[int, frozenset[str]] = {}
    for (row_id, diagnosis, fold), names in sorted(predicted.items()):
        if fold not in expected:
            test = split.holdout(notes, fold).test
            expected[fold] = frozenset(note.note_id for note in test)
        missing, extra = len(expected[fold] - names), len(names - expected[fold])
        if missing or extra:
            # note_id nese subject_id pacienta MIMIC; hláška ani log ho nesmí nést.
            msg = (
                f"Predikce neodpovídají testu foldu: řádek {row_id}, "
                f"diagnóza {diagnosis}, fold {fold}, chybí {missing}, navíc {extra}."
            )
            raise InvalidInputError(msg)

    for row_id, diagnosis in sorted({
        (row, diagnosis) for row, diagnosis, _ in predicted
    }):
        missing_folds = [
            str(fold)
            for fold in range(len(split.folds))
            if (row_id, diagnosis, fold) not in predicted
        ]
        if missing_folds:
            msg = (
                f"Predikce nejsou úplné: řádek {row_id}, diagnóza {diagnosis}, "
                f"chybí foldy {', '.join(missing_folds)}."
            )
            raise InvalidInputError(msg)


def truth_of(
    predictions: Sequence[Prediction], notes: Sequence[InputNote]
) -> tuple[bool, ...]:
    """Odvodí pravdu každé predikce z labelů dané diagnózy v kohortě.

    Args:
        predictions: Predikce ke zpracování.
        notes: Zprávy korpusu s labely diagnóz.

    Returns:
        Pravda ve stejném pořadí jako predikce.

    Raises:
        InvalidInputError: Některá predikce nemá zprávu ve vstupní tabulce.
    """
    notes_by_id = {note.note_id: note for note in notes}
    missing = sum(item.note_id not in notes_by_id for item in predictions)
    if missing:
        # Identifikátory zpráv nesou subject_id pacienta MIMIC; hlásíme jen počet.
        msg = f"Počet predikcí bez zprávy ve vstupní tabulce: {missing}."
        raise InvalidInputError(msg)
    return tuple(
        notes_by_id[item.note_id].has_label(item.diagnosis) for item in predictions
    )


def classify_scores(
    scores: Mapping[Diagnosis, Sequence[float]], thresholds: Mapping[Diagnosis, float]
) -> tuple[dict[Diagnosis, Classification], ...]:
    """Použije validační prahy pro každou diagnózu zprávy.

    Returns:
        Klasifikace v pořadí zpráv.
    """
    classifications = []
    for row in zip(*scores.values(), strict=True):
        classified = {}
        for diagnosis, score in zip(scores, row, strict=True):
            classified[diagnosis] = Classification(
                predicts_at_threshold(score, thresholds[diagnosis]), score
            )
        classifications.append(classified)
    return tuple(classifications)


def macro_f1(metrics: Sequence[DiagnosisMetrics]) -> float:
    """Spočítá průměr F1 kladné třídy přes právě pět diagnóz.

    Returns:
        Macro-F1 sloučených out-of-fold predikcí.

    Raises:
        InvalidInputError: Chybějící nebo opakovaná diagnóza.
    """
    if len(metrics) != len(Diagnosis) or {
        metric.diagnosis for metric in metrics
    } != set(Diagnosis):
        msg = "Macro-F1 vyžaduje každou z pěti diagnóz právě jednou."
        raise InvalidInputError(msg)
    return mean(metric.decision.f1 for metric in metrics)
