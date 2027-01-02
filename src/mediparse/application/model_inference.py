"""Use case inference: uložený model nad odloženými zprávami proti tréninku."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from mediparse.application.trained_corpus import held_out_texts
from mediparse.domain.evaluation import ensure_unique_keys
from mediparse.domain.model_inference import (
    ensure_predictions_present,
    ensure_same_predictions,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mediparse.application.cost_measurement import CostMeasurement
    from mediparse.application.ports.experiment import (
        InputTable,
        ModelSource,
        PredictionSink,
        PredictionSource,
        TextClassifier,
    )
    from mediparse.domain.costs import (
        BatchThroughput,
        ColdStart,
        GpuMeasurement,
        Latency,
    )
    from mediparse.domain.diagnosis import Diagnosis
    from mediparse.domain.environment import Hardware
    from mediparse.domain.evaluation import Prediction
    from mediparse.domain.model_inference import PredictionAgreement, VerificationSample


@dataclass(frozen=True)
class InferenceResult:
    """Ověřené predikce, parametry, studený start, latence a měření dávky."""

    parameters: int
    cold_start: ColdStart
    agreement: PredictionAgreement
    predictions: tuple[Prediction, ...]
    latency: Latency
    batch: BatchThroughput
    hardware: Hardware
    gpu: GpuMeasurement


@dataclass(frozen=True)
class ModelInference:
    """Uložený model nad odloženými zprávami: soulad, predikce a měření nákladů."""

    table: InputTable
    predictions: PredictionSource
    model: ModelSource
    inference: PredictionSink
    measurement: CostMeasurement
    thresholds: Mapping[Diagnosis, float]
    verification: VerificationSample
    sampled_batch: bool = False

    def run(self) -> InferenceResult:
        """Změří studený start, ověří vzorek a změří dávku i zahřátou inferenci.

        Pozice v hlášce nesouladu počítá pořadí ve vzorku, ne v predikcích tréninku.

        Returns:
            Ověřené predikce vzorku v pořadí tréninku, latence zpráv, čas dávky a HW
            s měřením GPU obou oken, studený start a počet parametrů.

        Raises:
            InvalidInputError: Odložená zpráva nemá text v tabulce, predikce jsou
                prázdné; ModelMismatchError, když uložený model dává jiné
                predikce než trénink.
        """
        expected = self.predictions.read()
        ensure_predictions_present(expected)
        ensure_unique_keys(expected)
        texts = held_out_texts(self.table, expected)
        note_ids = tuple(dict.fromkeys(item.note_id for item in expected))
        classifier, cold_start = self.measurement.cold_start(
            self.model.load,
            lambda model, text: model.classify([text]),
            texts[note_ids[0]],
        )
        agreement, predictions = self._verify(classifier, expected, texts)
        self.inference.write(predictions)
        batch_texts = [texts[note_id] for note_id in note_ids]
        if self.sampled_batch:
            # Lemmatizace celého foldu trvá řádově hodinu; dávka používá vzorek pro latenci.
            plan = self.measurement.plan
            batch_texts = self.measurement.sample(batch_texts, plan.samples, plan.seed)
        measured_latency, batch, observed = self.measurement.warm(
            classifier.classify, batch_texts
        )
        return InferenceResult(
            parameters=classifier.parameter_count,
            cold_start=cold_start,
            agreement=agreement,
            predictions=predictions,
            latency=measured_latency,
            batch=batch,
            hardware=observed.hardware,
            gpu=observed.measurement(),
        )

    def _verify(
        self,
        classifier: TextClassifier,
        expected: tuple[Prediction, ...],
        texts: Mapping[str, str],
    ) -> tuple[PredictionAgreement, tuple[Prediction, ...]]:
        note_ids = tuple(dict.fromkeys(item.note_id for item in expected))
        sampled_ids = set(
            self.measurement.sample(
                note_ids, self.verification.notes, self.verification.seed
            )
        )
        verified_ids = tuple(note_id for note_id in note_ids if note_id in sampled_ids)
        actual = classifier.classify([texts[note_id] for note_id in verified_ids])
        keyed = {
            (note_id, d): value
            for note_id, row in zip(verified_ids, actual, strict=True)
            for d, value in row.items()
        }
        sampled_predictions = tuple(
            item for item in expected if item.note_id in sampled_ids
        )
        agreement = ensure_same_predictions(
            sampled_predictions,
            keyed,
            thresholds=self.thresholds,
            precision=classifier.precision,
        )
        predictions = tuple(
            replace(
                item,
                predicted=keyed[item.note_id, item.diagnosis].predicted,
                score=keyed[item.note_id, item.diagnosis].score,
            )
            for item in sampled_predictions
        )
        return agreement, predictions
