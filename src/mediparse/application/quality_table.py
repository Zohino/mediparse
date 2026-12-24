"""Ověření vstupů a složení veřejných intervalů kvality modelů."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from math import isclose
from typing import TYPE_CHECKING, Protocol

from mediparse.application.run_table import verified_rows
from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.quality import (
    ConfusionCounts,
    PatientOutcome,
    QualityManifest,
    QualityRecord,
    compared_pairs,
)
from mediparse.domain.run_manifest import ensure_lineage

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from mediparse.application.ports.corpus import NoteStream
    from mediparse.application.ports.experiment import PredictionSource
    from mediparse.application.ports.provenance import (
        Artifact,
        EnvironmentSource,
        LoadedInput,
        ManifestSink,
    )
    from mediparse.application.run_table import EvaluatedRow, VerifiedRow
    from mediparse.domain.bootstrap import BootstrapPlan
    from mediparse.domain.identity import RowId, SubjectId
    from mediparse.domain.quality import QualityEstimate, QualityEstimates

logger = logging.getLogger(__name__)


class QualityBootstrap(Protocol):
    """Párový odhad kvality a rozdílů při losování celých pacientů."""

    def estimates(
        self,
        rows: Mapping[RowId, Mapping[SubjectId, PatientOutcome]],
        pairs: Sequence[tuple[RowId, RowId]],
        plan: BootstrapPlan,
    ) -> QualityEstimates:
        """Vrátí odhady v pořadí řádků a dvojic."""


class QualitySink(Protocol):
    """Zapisovač veřejných agregátů kvality."""

    def write(self, records: Sequence[QualityRecord]) -> None:
        """Zapíše agregáty v pořadí vstupu."""


@dataclass(frozen=True)
class PredictionFile:
    """Predikce foldu a soubor k ověření jejich původu."""

    source: PredictionSource
    file: Artifact


@dataclass(frozen=True)
class QualityRow:
    """Evaluace a predikce jednoho hlavního řádku matice."""

    evaluated: EvaluatedRow
    predictions: Sequence[PredictionFile]


@dataclass(frozen=True)
class QualityTable:
    """Ověření původu a párování před výpočtem intervalů."""

    rows: Sequence[QualityRow]
    notes: NoteStream
    cohort_file: Artifact
    plan: LoadedInput[BootstrapPlan]
    bootstrap: QualityBootstrap
    sink: QualitySink
    quality_file: Artifact
    environment: EnvironmentSource
    manifest: ManifestSink[QualityManifest]

    def run(self) -> tuple[QualityRecord, ...]:
        """Ověří vstupy a zapíše agregáty s manifestem.

        Returns:
            Zapsané záznamy řádků a následně dvojic.

        Raises:
            InvalidInputError: Původ, párování nebo bodové F1 neodpovídají evaluaci.
        """
        verified = verified_rows(tuple(row.evaluated for row in self.rows))
        for row, evaluated in zip(self.rows, verified, strict=True):
            _verify_predictions(row, evaluated, self.cohort_file)
        labels = {note.note_id: note.labels for note in self.notes.stream()}
        outcomes = {
            evaluated.manifest.value.row_id: _patient_outcomes(row.predictions, labels)
            for row, evaluated in zip(self.rows, verified, strict=True)
        }
        _ensure_same_patients(outcomes)
        plan = self.plan.read()
        pairs = compared_pairs(tuple(outcomes))
        estimates = self.bootstrap.estimates(outcomes, pairs, plan.value)
        by_id = {row.manifest.value.row_id: row for row in verified}
        records = []
        for row, values in zip(verified, estimates.rows, strict=True):
            _ensure_verified_f1(row, values)
            records.extend(_records(row, None, values))
        for (baseline, row_id), values in zip(
            pairs, estimates.differences, strict=True
        ):
            records.extend(_records(by_id[row_id], baseline, values))
        self.sink.write(records)
        first = verified[0].manifest.value
        self.manifest.write(
            QualityManifest(
                bootstrap=plan.value,
                bootstrap_sha256=plan.sha256,
                dataset_sha256=first.dataset_sha256,
                split_sha256=first.split_sha256,
                evaluation_manifests={
                    key: row.manifest.sha256 for key, row in by_id.items()
                },
                quality_sha256=self.quality_file.sha256(),
                environment=self.environment.capture(),
            )
        )
        logger.info("Zapsána tabulka kvality: %d agregátů.", len(records))
        return tuple(records)


def _ensure_same_patients(
    rows: Mapping[RowId, Mapping[SubjectId, PatientOutcome]],
) -> None:
    reference = None
    for row in rows.values():
        population = {subject: (item.fold, item.notes) for subject, item in row.items()}
        if reference is not None and population != reference:
            msg = "Řádky mají různé pacienty, foldy nebo počty zpráv."
            raise InvalidInputError(msg)
        reference = population


def _ensure_verified_f1(row: VerifiedRow, values: Sequence[QualityEstimate]) -> None:
    expected = {
        record.metrics.diagnosis: record.metrics.decision.f1 for record in row.records
    }
    for value in values:
        if value.diagnosis is not None and not isclose(
            value.estimate, expected[value.diagnosis], abs_tol=1e-9
        ):
            msg = "Bodový odhad F1 neodpovídá ověřeným metrikám."
            raise InvalidInputError(msg)


def _verify_predictions(
    row: QualityRow, evaluated: VerifiedRow, cohort: Artifact
) -> None:
    manifest = evaluated.manifest.value
    if len(row.predictions) != len(manifest.folds):
        msg = "Počet souborů predikcí neodpovídá počtu foldů evaluace."
        raise InvalidInputError(msg)
    ensure_lineage(manifest, {"dataset_sha256": cohort.sha256()}, subject=cohort.source)
    for prediction, fold in zip(row.predictions, manifest.folds, strict=True):
        ensure_lineage(
            fold,
            {"predictions_sha256": prediction.file.sha256()},
            subject=prediction.file.source,
        )


def _patient_outcomes(
    files: Sequence[PredictionFile], labels: Mapping[str, frozenset[Diagnosis]]
) -> dict[SubjectId, PatientOutcome]:
    counts: dict[SubjectId, dict[Diagnosis, list[int]]] = {}
    notes: dict[SubjectId, set[str]] = {}
    folds = {}
    for file in files:
        predictions = file.source.read()
        missing = sum(prediction.note_id not in labels for prediction in predictions)
        if missing:
            msg = f"Počet predikcí bez zprávy v kohortě: {missing}."
            raise InvalidInputError(msg)
        for prediction in predictions:
            subject = prediction.subject_id
            if subject not in counts:
                counts[subject] = {diagnosis: [0, 0, 0] for diagnosis in Diagnosis}
                notes[subject] = set()
                folds[subject] = prediction.fold
            actual = prediction.diagnosis in labels[prediction.note_id]
            predicted = prediction.predicted
            values = counts[subject][prediction.diagnosis]
            values[0] += actual and predicted
            values[1] += not actual and predicted
            values[2] += actual and not predicted
            notes[subject].add(prediction.note_id)
    return {
        subject: PatientOutcome(
            folds[subject],
            len(notes[subject]),
            {
                diagnosis: ConfusionCounts(*values)
                for diagnosis, values in diagnoses.items()
            },
        )
        for subject, diagnoses in counts.items()
    }


def _records(
    row: VerifiedRow, baseline: RowId | None, values: Sequence[QualityEstimate]
) -> tuple[QualityRecord, ...]:
    manifest = row.manifest.value
    return tuple(
        QualityRecord(
            row_id=manifest.row_id,
            baseline_row_id=baseline,
            metric=value.metric,
            diagnosis=value.diagnosis,
            estimate=value.estimate,
            low=value.interval.low,
            high=value.interval.high,
            fold_min=value.fold_min,
            fold_max=value.fold_max,
            evaluation_manifest_sha256=row.manifest.sha256,
            metrics_sha256=manifest.metrics_sha256,
            dataset_sha256=manifest.dataset_sha256,
            split_sha256=manifest.split_sha256,
        )
        for value in values
    )
