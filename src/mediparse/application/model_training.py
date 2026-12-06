"""Trénink řádku a foldu pěti diagnóz s jednou vnitřní validační částí."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from mediparse.application.ports.experiment import ScoringModel
from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.evaluation import Prediction, classify_scores
from mediparse.domain.split import ensure_patients_per_class, held_out_patients
from mediparse.domain.training import TrainingReport
from mediparse.domain.tuning import diagnosis_max_f1

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mediparse.application.ports.experiment import (
        BranchTrainer,
        InputTable,
        ModelStore,
        PatientPartitioner,
        PredictionSink,
        SplitSource,
    )
    from mediparse.domain.input_note import InputNote
    from mediparse.domain.training import TrainingConfig


def _checked_labels(
    notes: Sequence[InputNote], patients_per_class: int
) -> dict[Diagnosis, list[bool]]:
    labels = {d: [note.has_label(d) for note in notes] for d in Diagnosis}
    subjects = [note.subject_id for note in notes]
    for diagnosis in Diagnosis:
        ensure_patients_per_class(
            labels[diagnosis], subjects, diagnosis, patients_per_class
        )
    return labels


@dataclass(frozen=True)
class ModelTraining[M: ScoringModel]:
    """Učí všech pět diagnóz bez refitu a zapisuje pouze predikce testu."""

    table: InputTable
    split: SplitSource
    partitioner: PatientPartitioner
    trainer: BranchTrainer[M]
    store: ModelStore[M]
    predictions: PredictionSink

    def run(self, config: TrainingConfig) -> TrainingReport:
        """Oddělí fit a validaci po pacientech, zvolí prahy a predikuje test.

        Returns:
            Velikosti částí, provenance splitu, prahy a konvergence.
        """
        notes = self.table.read()
        shared = self.split.read()
        holdout = shared.split.holdout(notes, config.fold)
        _checked_labels(holdout.train + holdout.test, shared.config.folds)
        held = held_out_patients(
            holdout.train,
            config.validation_parts,
            config.seed,
            self.partitioner.partition,
        )
        fit = tuple(note for note in holdout.train if note.subject_id not in held)
        validation = tuple(note for note in holdout.train if note.subject_id in held)
        fit_labels, validation_labels = (
            _checked_labels(fit, 1),
            _checked_labels(validation, 1),
        )
        fitted = self.trainer.fit(
            [note.text for note in fit],
            fit_labels,
            [note.text for note in validation],
            validation_labels,
        )
        thresholds = {
            d: value.threshold
            for d, value in diagnosis_max_f1(
                validation_labels, fitted.scores([note.text for note in validation])
            ).items()
        }
        classifications = classify_scores(
            fitted.scores([note.text for note in holdout.test]), thresholds
        )
        predictions = [
            Prediction(
                config.row_id,
                holdout.fold,
                note.note_id,
                note.subject_id,
                d,
                predicted=classification[d].predicted,
                score=classification[d].score,
            )
            for note, classification in zip(holdout.test, classifications, strict=True)
            for d in Diagnosis
        ]
        self.store.save(fitted.model, thresholds)
        self.predictions.write(predictions)
        return TrainingReport(
            train_notes=len(fit),
            validation_notes=len(validation),
            test_notes=len(holdout.test),
            split_config=shared.config,
            split_sha256=shared.split.sha256(),
            thresholds=thresholds,
            converged=fitted.converged,
            best_epoch=fitted.best_epoch,
        )
