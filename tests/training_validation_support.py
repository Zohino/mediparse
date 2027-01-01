"""Paměťová sestava tréninku sdílená testy tréninku a skórování validace."""

from __future__ import annotations

from unittest.mock import Mock

from mediparse.application.model_training import ModelTraining
from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.input_note import InputNote
from mediparse.domain.language import Language
from mediparse.domain.scoring_model import FittedBranch
from mediparse.domain.split import SharedSplit, Split
from tests.model_support import diagnosis_notes, split_config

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


def training_step(
    notes: tuple[InputNote, ...] = NOTES, shared: SharedSplit = SHARED
) -> tuple[ModelTraining, Mock, Mock, Mock]:
    """Složí trénink se zaznamenávajícím trenérem a pevnými skóre.

    Returns:
        Use case, trenér, úložiště modelu a zapisovač predikcí.
    """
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
