"""Use case inference: uložený model nad odloženými zprávami proti tréninku."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from mediparse.domain.costs import BatchThroughput, latency
from mediparse.domain.evaluation import ensure_unique_keys
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.model_inference import (
    ensure_predictions_present,
    ensure_same_predictions,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from random import Random

    from mediparse.application.ports.experiment import (
        Clock,
        HardwareObserver,
        InputTable,
        MeasurementThreads,
        ModelSource,
        PredictionSink,
        PredictionSource,
        TextClassifier,
    )
    from mediparse.domain.costs import GpuMeasurement, Latency, LatencyPlan
    from mediparse.domain.diagnosis import Diagnosis
    from mediparse.domain.environment import Hardware
    from mediparse.domain.evaluation import Prediction
    from mediparse.domain.model_inference import PredictionAgreement, VerificationSample


@dataclass(frozen=True)
class InferenceResult:
    """Ověřené predikce vzorku s latencí zpráv a měřením celé dávky."""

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
    clock: Clock
    plan: LatencyPlan
    hardware: HardwareObserver
    cpu_clock: Clock
    threads: MeasurementThreads
    thread_count: int
    random_source: Callable[[int], Random]
    thresholds: Mapping[Diagnosis, float]
    verification: VerificationSample

    def run(self) -> InferenceResult:
        """Ověří a zapíše vzorek predikcí a změří celou dávku i zahřátou inferenci.

        Pozice v hlášce nesouladu počítá pořadí ve vzorku, ne v predikcích tréninku.

        Returns:
            Ověřené predikce vzorku v pořadí tréninku, latence zpráv, čas dávky a HW
            s měřením GPU okna dávky.

        Raises:
            InvalidInputError: Odložená zpráva nemá text v tabulce, predikce jsou
                prázdné; ModelMismatchError, když uložený model dává jiné
                predikce než trénink.
        """
        expected = self.predictions.read()
        ensure_predictions_present(expected)
        ensure_unique_keys(expected)
        texts = {note.note_id: note.text for note in self.table.read()}
        missing = sum(item.note_id not in texts for item in expected)
        if missing:
            # note_id nese subject_id pacienta MIMIC; hláška ani log ho nesmí nést.
            msg = f"Počet odložených zpráv bez textu ve vstupní tabulce: {missing}."
            raise InvalidInputError(msg)
        classifier = self.model.load()
        note_ids = tuple(dict.fromkeys(item.note_id for item in expected))
        sampled = set(
            self._sample(note_ids, self.verification.notes, self.verification.seed)
        )
        verified_ids = tuple(note_id for note_id in note_ids if note_id in sampled)
        actual = classifier.classify([texts[note_id] for note_id in verified_ids])
        keyed = {
            (note_id, d): value
            for note_id, row in zip(verified_ids, actual, strict=True)
            for d, value in row.items()
        }
        checked = tuple(item for item in expected if item.note_id in sampled)
        agreement = ensure_same_predictions(
            checked, keyed, thresholds=self.thresholds, precision=classifier.precision
        )
        predictions = tuple(
            replace(
                item,
                predicted=keyed[item.note_id, item.diagnosis].predicted,
                score=keyed[item.note_id, item.diagnosis].score,
            )
            for item in checked
        )
        self.inference.write(predictions)
        return self._measure(
            classifier, [texts[note_id] for note_id in note_ids], predictions, agreement
        )

    def _measure(
        self,
        classifier: TextClassifier,
        texts: Sequence[str],
        predictions: tuple[Prediction, ...],
        agreement: PredictionAgreement,
    ) -> InferenceResult:
        with self.threads.limit(self.thread_count):
            # Dávka i jednotlivé zprávy měří ustálený provoz bez prvních alokací a cache.
            for index in range(self.plan.warmup):
                classifier.classify([texts[index % len(texts)]])
            # Pravidlo počítá energii jen za dávku; CPU čas zahrnuje i vzorkovač NVML.
            with self.hardware.observe() as observed:
                cpu_started = self.cpu_clock.now()
                started = self.clock.now()
                classifier.classify(texts)
                finished = self.clock.now()
                cpu_finished = self.cpu_clock.now()
            batch = BatchThroughput(
                notes=len(texts),
                seconds=finished - started,
                cpu_seconds=cpu_finished - cpu_started,
            )
            measured_latency = self._measure_latency(classifier, texts)
        return InferenceResult(
            agreement,
            predictions,
            measured_latency,
            batch,
            observed.hardware,
            observed.measurement(),
        )

    def _measure_latency(
        self, classifier: TextClassifier, texts: Sequence[str]
    ) -> Latency:
        durations = []
        # Pro provoz po jedné zprávě měříme dávku 1; celá dávka má vlastní propustnost.
        for text in self._sample(texts, self.plan.samples, self.plan.seed):
            started = self.clock.now()
            classifier.classify([text])
            durations.append(self.clock.now() - started)
        return latency(durations)

    def _sample[T](self, items: Sequence[T], count: int, seed: int) -> list[T]:
        return self.random_source(seed).sample(items, min(count, len(items)))
