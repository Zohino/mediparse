"""Use case inference: uložený model nad odloženými zprávami proti tréninku."""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from mediparse.application.trained_corpus import held_out_texts
from mediparse.domain.costs import BatchThroughput, ColdStart, latency
from mediparse.domain.evaluation import ensure_unique_keys
from mediparse.domain.measurement import package_energy_joules
from mediparse.domain.model_inference import (
    ensure_predictions_present,
    ensure_same_predictions,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from random import Random

    from mediparse.application.ports.experiment import (
        Clock,
        CpuPackageEnergy,
        HardwareObservation,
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


logger = logging.getLogger(__name__)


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
    clock: Clock
    plan: LatencyPlan
    hardware: HardwareObserver
    cpu_clock: Clock
    package_energy: CpuPackageEnergy
    threads: MeasurementThreads
    thread_count: int
    random_source: Callable[[int], Random]
    thresholds: Mapping[Diagnosis, float]
    verification: VerificationSample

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
        classifier, cold_start = self._cold_start(texts[note_ids[0]])
        agreement, predictions = self._verify(classifier, expected, texts)
        self.inference.write(predictions)
        measured_latency, batch, observed = self._measure(
            classifier, [texts[note_id] for note_id in note_ids]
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
            self._sample(note_ids, self.verification.notes, self.verification.seed)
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

    def _cold_start(self, text: str) -> tuple[TextClassifier, ColdStart]:
        with self.hardware.observe() as observed:
            started = self.clock.now()
            classifier = self.model.load()
            loaded = self.clock.now()
            # Načtení sítě nastaví torch jedno vlákno; dřívější limit by se přepsal.
            with self.threads.limit(self.thread_count):
                called = self.clock.now()
                classifier.classify([text])
                answered = self.clock.now()
        return classifier, ColdStart(
            load_seconds=loaded - started,
            first_call_seconds=answered - called,
            gpu=observed.measurement(),
        )

    def _measure(
        self, classifier: TextClassifier, texts: Sequence[str]
    ) -> tuple[Latency, BatchThroughput, HardwareObservation]:
        with self.threads.limit(self.thread_count):
            # Dávka i jednotlivé zprávy měří ustálený provoz bez prvních alokací a cache.
            for index in range(self.plan.warmup):
                classifier.classify([texts[index % len(texts)]])
            # Čítač pouzdra uvnitř okna NVML sdílí hranice CPU a GPU;
            # vně hodin dávky jeho čtení nezvětšuje čas dávky.
            with self.hardware.observe() as observed:
                energy_started = self.package_energy.read_joules()
                cpu_started = self.cpu_clock.now()
                started = self.clock.now()
                classifier.classify(texts)
                finished = self.clock.now()
                cpu_finished = self.cpu_clock.now()
                energy_finished = self.package_energy.read_joules()
            batch = BatchThroughput(
                notes=len(texts),
                seconds=finished - started,
                cpu_seconds=cpu_finished - cpu_started,
                cpu_package_joules=package_energy_joules(
                    energy_started, energy_finished
                ),
            )
            if batch.cpu_package_joules is None:
                logger.warning(
                    "Energie pouzdra CPU nezměřena: čítač RAPL na tomto stroji není."
                )
            measured_latency = self._measure_latency(classifier, texts)
        return measured_latency, batch, observed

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
