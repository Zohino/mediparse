"""Kalibrace na validaci a veřejné agregáty nad odloženými predikcemi."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from statistics import fmean
from typing import TYPE_CHECKING, Protocol

from mediparse.application.predicted_rows import (
    PredictionFile,
    known_predictions,
    verified_predictions,
)
from mediparse.domain.calibration import (
    BINS,
    CalibrationBinRecord,
    CalibrationManifest,
    CalibrationMethod,
    CalibrationRecord,
    brier_score,
    cross_fitted_brier,
    expected_calibration_error,
    merged_bins,
    primary_method,
    reliability_bins,
)
from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.evaluation import fold_spread
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.run_manifest import ensure_lineage
from mediparse.domain.split import ensure_enough_patients

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from mediparse.application.ports.corpus import NoteStream
    from mediparse.application.ports.experiment import PatientPartitioner
    from mediparse.application.ports.provenance import (
        Artifact,
        EnvironmentSource,
        LoadedInput,
        ManifestSink,
    )
    from mediparse.application.predicted_rows import PredictedRow
    from mediparse.application.run_table import VerifiedRow
    from mediparse.domain.calibration import (
        CalibrationPlan,
        ProbabilityMap,
        ReliabilityBin,
    )
    from mediparse.domain.evaluation import FoldSpread, Prediction
    from mediparse.domain.identity import SubjectId
    from mediparse.domain.validation_scoring import ValidationManifest

logger = logging.getLogger(__name__)


class Calibrator(Protocol):
    """Knihovní odhad převodu ze skóre na pravděpodobnost."""

    def fit(self, scores: Sequence[float], truth: Sequence[bool]) -> ProbabilityMap:
        """Naučí převod z validační části jediného foldu."""


class CalibrationSink(Protocol):
    """Zápis souhrnných metrik kalibrace."""

    def write(self, records: Sequence[CalibrationRecord]) -> None:
        """Zapíše veřejné agregáty."""


class CalibrationBinSink(Protocol):
    """Zápis pásem pro graf kalibrace."""

    def write(self, records: Sequence[CalibrationBinRecord]) -> None:
        """Zapíše veřejná pásma."""


@dataclass(frozen=True)
class ValidationFile:
    """Validační skóre a manifest jejich původu."""

    manifest: LoadedInput[ValidationManifest]
    predictions: PredictionFile


@dataclass(frozen=True)
class CalibrationTable:
    """Ověření vstupů a srovnatelná kalibrace hlavních modelů."""

    rows: Sequence[PredictedRow]
    validations: Sequence[Sequence[ValidationFile]]
    notes: NoteStream
    cohort_file: Artifact
    calibrators: Mapping[CalibrationMethod, Calibrator]
    plan: LoadedInput[CalibrationPlan]
    partitioner: PatientPartitioner
    sink: CalibrationSink
    bins_sink: CalibrationBinSink
    calibration_file: Artifact
    bins_file: Artifact
    environment: EnvironmentSource
    manifest: ManifestSink[CalibrationManifest]

    def run(self) -> None:
        """Naučí převody po foldech a zapíše agregáty nad testem.

        Raises:
            InvalidInputError: Počty nebo původ validačních souborů nesouhlasí.
        """
        plan = self.plan.read()
        verified = verified_predictions(self.rows, self.cohort_file)
        if len(self.validations) != len(verified):
            msg = "Počet řádků validace neodpovídá evaluaci."
            raise InvalidInputError(msg)
        labels = {note.note_id: note.labels for note in self.notes.stream()}
        records: list[CalibrationRecord] = []
        bins_records: list[CalibrationBinRecord] = []
        validation_digests = {}
        validation_scores: dict[CalibrationMethod, list[tuple[float, ...]]] = {
            method: [] for method in CalibrationMethod
        }
        for row, evaluated, validations in zip(
            self.rows, verified, self.validations, strict=True
        ):
            validation_digests[evaluated.manifest.value.row_id] = _verify_validations(
                validations, evaluated
            )
            row_records, row_bins, row_brier = self._row_calibration(
                row, evaluated, validations, labels, plan.value
            )
            for method, scores in row_brier.items():
                validation_scores[method].append(scores)
            records.extend(row_records)
            bins_records.extend(row_bins)
        validation_brier = _mean_validation_brier(validation_scores)
        primary = primary_method(validation_brier)
        self.sink.write(records)
        self.bins_sink.write(bins_records)
        first = verified[0].manifest.value
        self.manifest.write(
            CalibrationManifest(
                bins=BINS,
                plan_sha256=plan.sha256,
                validation_brier=validation_brier,
                primary_method=primary,
                dataset_sha256=first.dataset_sha256,
                split_sha256=first.split_sha256,
                evaluation_manifests={
                    row.manifest.value.row_id: row.manifest.sha256 for row in verified
                },
                validation_manifests=validation_digests,
                calibration_sha256=self.calibration_file.sha256(),
                bins_sha256=self.bins_file.sha256(),
                environment=self.environment.capture(),
            )
        )
        logger.info(
            "Hlavní převod %s; validační Brier: %s.",
            primary,
            {method: fmean(values) for method, values in validation_brier.items()},
        )
        logger.info(
            "Zapsána kalibrace: %d souhrnů a %d pásem.", len(records), len(bins_records)
        )

    def _row_calibration(
        self,
        row: PredictedRow,
        evaluated: VerifiedRow,
        validations: Sequence[ValidationFile],
        labels: Mapping[str, frozenset[Diagnosis]],
        plan: CalibrationPlan,
    ) -> tuple[
        list[CalibrationRecord],
        list[CalibrationBinRecord],
        dict[CalibrationMethod, tuple[float, ...]],
    ]:
        records: list[CalibrationRecord] = []
        bins_records: list[CalibrationBinRecord] = []
        tests = [known_predictions(file, labels) for file in row.predictions]
        held = [known_predictions(file.predictions, labels) for file in validations]
        provenance = {
            "row_id": evaluated.manifest.value.row_id,
            "evaluation_manifest_sha256": evaluated.manifest.sha256,
            "metrics_sha256": evaluated.manifest.value.metrics_sha256,
            "dataset_sha256": evaluated.manifest.value.dataset_sha256,
            "split_sha256": evaluated.manifest.value.split_sha256,
        }
        validation_scores: dict[CalibrationMethod, list[tuple[float, ...]]] = {
            method: [] for method in CalibrationMethod
        }
        for diagnosis in Diagnosis:
            folds = self._diagnosis_folds(diagnosis, tests, held, labels, plan)
            for method in CalibrationMethod:
                brier, ece, bins, validation_brier = _calibrated_diagnosis(
                    folds, self.calibrators[method]
                )
                validation_scores[method].append(validation_brier)
                records.append(
                    CalibrationRecord(
                        diagnosis=diagnosis,
                        method=method,
                        brier_mean=brier.mean,
                        brier_sd=brier.sd,
                        ece_mean=ece.mean,
                        ece_sd=ece.sd,
                        validation_brier_mean=fmean(validation_brier),
                        **provenance,
                    )
                )
                bins_records.extend(
                    CalibrationBinRecord(
                        diagnosis=diagnosis,
                        method=method,
                        bin=item.index,
                        notes=item.notes,
                        positives=item.positives,
                        mean_probability=item.mean_probability,
                        observed_share=item.observed_share,
                        **provenance,
                    )
                    for item in bins
                )
        return (
            records,
            bins_records,
            _mean_validation_brier(validation_scores),
        )

    def _diagnosis_folds(
        self,
        diagnosis: Diagnosis,
        tests: Sequence[Sequence[Prediction]],
        validations: Sequence[Sequence[Prediction]],
        labels: Mapping[str, frozenset[Diagnosis]],
        plan: CalibrationPlan,
    ) -> tuple[CalibrationFold, ...]:
        folds = []
        for test, validation in zip(tests, validations, strict=True):
            scores, truth = _scores_and_truth(validation, diagnosis, labels)
            subjects = [
                item.subject_id for item in validation if item.diagnosis is diagnosis
            ]
            ensure_enough_patients(subjects, plan.parts)
            parts = self.partitioner.partition(
                subjects, [int(t) for t in truth], plan.parts, plan.seed
            )
            test_scores, test_truth = _scores_and_truth(test, diagnosis, labels)
            folds.append(
                CalibrationFold(scores, truth, subjects, parts, test_scores, test_truth)
            )
        return tuple(folds)


def _mean_validation_brier(
    scores: Mapping[CalibrationMethod, Sequence[Sequence[float]]],
) -> dict[CalibrationMethod, tuple[float, ...]]:
    return {
        method: tuple(map(fmean, zip(*folds, strict=True)))
        for method, folds in scores.items()
    }


def _verify_validations(
    files: Sequence[ValidationFile], evaluated: VerifiedRow
) -> tuple[str, ...]:
    manifest = evaluated.manifest.value
    if len(files) != len(manifest.folds):
        msg = "Počet validačních souborů neodpovídá počtu foldů evaluace."
        raise InvalidInputError(msg)
    digests = []
    for file, fold in zip(files, manifest.folds, strict=True):
        loaded = file.manifest.read()
        ensure_lineage(
            loaded.value,
            {
                "training_manifest_sha256": fold.training_manifest_sha256,
                "scores_sha256": file.predictions.file.sha256(),
                "dataset_sha256": manifest.dataset_sha256,
                "split_sha256": manifest.split_sha256,
            },
            subject="Validace neodpovídá evaluaci",
        )
        digests.append(loaded.sha256)
    return tuple(digests)


@dataclass(frozen=True)
class CalibrationFold:
    """Společné vstupy obou převodů jedné diagnózy a foldu."""

    validation_scores: Sequence[float]
    validation_truth: Sequence[bool]
    subjects: Sequence[SubjectId]
    parts: Sequence[frozenset[SubjectId]]
    test_scores: Sequence[float]
    test_truth: Sequence[bool]


def _calibrated_diagnosis(
    folds: Sequence[CalibrationFold],
    calibrator: Calibrator,
) -> tuple[FoldSpread, FoldSpread, tuple[ReliabilityBin, ...], tuple[float, ...]]:
    brier, ece, bins, validation_brier = [], [], [], []
    for fold in folds:
        validation_brier.append(
            cross_fitted_brier(
                fold.validation_scores,
                fold.validation_truth,
                fold.subjects,
                fold.parts,
                calibrator.fit,
            )
        )
        scaling = calibrator.fit(fold.validation_scores, fold.validation_truth)
        probabilities = scaling.probabilities(fold.test_scores)
        fold_bins = reliability_bins(fold.test_truth, probabilities)
        bins.append(fold_bins)
        brier.append(brier_score(fold.test_truth, probabilities))
        ece.append(expected_calibration_error(fold_bins))
    return (
        fold_spread(brier),
        fold_spread(ece),
        merged_bins(bins),
        tuple(validation_brier),
    )


def _scores_and_truth(
    predictions: Sequence[Prediction],
    diagnosis: Diagnosis,
    labels: Mapping[str, frozenset[Diagnosis]],
) -> tuple[list[float], list[bool]]:
    selected = [
        prediction for prediction in predictions if prediction.diagnosis is diagnosis
    ]
    return [prediction.score for prediction in selected], [
        diagnosis in labels[prediction.note_id] for prediction in selected
    ]
