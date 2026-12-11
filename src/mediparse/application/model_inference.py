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
    from collections.abc import Sequence

    from mediparse.application.ports.experiment import (
        Clock,
        InputTable,
        ModelSource,
        PredictionSink,
        PredictionSource,
        TextClassifier,
    )
    from mediparse.domain.costs import Latency, LatencyPlan
    from mediparse.domain.evaluation import Prediction


@dataclass(frozen=True)
class InferenceResult:
    """Predikce uloženého modelu s latencí zpráv a měřením celé dávky."""

    predictions: tuple[Prediction, ...]
    latency: Latency
    batch: BatchThroughput


@dataclass(frozen=True)
class ModelInference:
    """Uložený model nad odloženými zprávami: soulad, predikce a měření nákladů."""

    table: InputTable
    predictions: PredictionSource
    model: ModelSource
    inference: PredictionSink
    clock: Clock
    plan: LatencyPlan

    def run(self) -> InferenceResult:
        """Ověří a zapíše predikce načteného modelu a změří dávku i zahřátou inferenci.

        Returns:
            Predikce v pořadí tréninku, latence zpráv a doba klasifikace dávky.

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
        ordered_texts = [texts[note_id] for note_id in note_ids]
        # Dávka i jednotlivé zprávy mají měřit ustálený provoz bez prvních alokací a cache.
        for index in range(self.plan.warmup):
            classifier.classify([ordered_texts[index % len(ordered_texts)]])
        started = self.clock.now()
        actual = classifier.classify(ordered_texts)
        finished = self.clock.now()
        batch = BatchThroughput(
            notes=len(note_ids), seconds=finished - started, cpu_seconds=0.0
        )
        keyed = {
            (note_id, d): value
            for note_id, row in zip(note_ids, actual, strict=True)
            for d, value in row.items()
        }
        ensure_same_predictions(expected, keyed)
        predictions = tuple(
            replace(
                item,
                predicted=keyed[item.note_id, item.diagnosis].predicted,
                score=keyed[item.note_id, item.diagnosis].score,
            )
            for item in expected
        )
        self.inference.write(predictions)
        return InferenceResult(
            predictions, self._measure_latency(classifier, ordered_texts), batch
        )

    def _measure_latency(
        self, classifier: TextClassifier, texts: Sequence[str]
    ) -> Latency:
        durations = []
        # Pro provoz po jedné zprávě měříme dávku 1; celá dávka má vlastní propustnost.
        for text in texts[: self.plan.samples]:
            started = self.clock.now()
            classifier.classify([text])
            durations.append(self.clock.now() - started)
        return latency(durations)
