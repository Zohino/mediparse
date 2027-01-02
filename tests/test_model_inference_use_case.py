"""Use case inference: klasifikace odložených zpráv uloženým modelem a zápis predikcí."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from itertools import repeat
from random import Random
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest

from mediparse.application.cost_measurement import CostMeasurement
from mediparse.application.lemmatized_model import LemmatizedModel
from mediparse.application.model_inference import InferenceResult, ModelInference
from mediparse.domain.costs import GpuMeasurement, LatencyPlan
from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.evaluation import Classification, Prediction
from mediparse.domain.input_note import InputNote
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.language import Language
from mediparse.domain.model_inference import (
    VERIFICATION_SAMPLE,
    ModelMismatchError,
    VerificationSample,
)
from mediparse.domain.scoring_model import ScorePrecision
from tests.inference_support import HELD_OUT, NOTES
from tests.manifest_support import training_manifest
from tests.model_support import prediction

if TYPE_CHECKING:
    from collections.abc import Generator, Iterator, Mapping, Sequence

    from mediparse.application.ports.experiment import TextClassifier


ANSWER = (
    Classification(predicted=True, score=1.5),
    Classification(predicted=False, score=-0.5),
)
PLAN = LatencyPlan(warmup=0, samples=1, seed=0)
TWENTY_NOTES = tuple(
    InputNote(f"{i + 1}-DS-1", i + 1, Language.EN, f"t{i:02}", frozenset())
    for i in range(20)
)


@dataclass
class _FakeTable:
    notes: Sequence[InputNote]

    def read(self) -> tuple[InputNote, ...]:
        return tuple(self.notes)


@dataclass
class _FakePredictions:
    items: Sequence[Prediction]

    def read(self) -> tuple[Prediction, ...]:
        return tuple(self.items)


@dataclass
class _FakeClassifier:
    answer: tuple[Classification, ...]
    precision: ScorePrecision = ScorePrecision.DOUBLE
    parameter_count: int = 42
    calls: list[tuple[str, ...]] = field(default_factory=list)

    def classify(
        self, texts: Sequence[str]
    ) -> tuple[Mapping[Diagnosis, Classification], ...]:
        if not texts:
            msg = "Found array with 0 sample(s)"
            raise ValueError(msg)
        self.calls.append(tuple(texts))
        return tuple(
            dict.fromkeys(Diagnosis, item) for item in self.answer[: len(texts)]
        )


@dataclass
class _FakeModel:
    classifier: _FakeClassifier

    def load(self) -> TextClassifier:
        return self.classifier


@dataclass
class _FakeSink:
    written: list[tuple[Prediction, ...]] = field(default_factory=list)

    def write(self, predictions: Sequence[Prediction]) -> None:
        self.written.append(tuple(predictions))


@dataclass
class _FakeClock:
    times: Iterator[float] = field(default_factory=lambda: repeat(0.0))

    def now(self) -> float:
        return next(self.times)


def _use_case(  # ruff: ignore[too-many-arguments]
    *,
    notes: Sequence[InputNote] = NOTES,
    items: Sequence[Prediction] = HELD_OUT,
    answer: tuple[Classification, ...] = ANSWER,
    clock: _FakeClock | None = None,
    plan: LatencyPlan = PLAN,
    precision: ScorePrecision = ScorePrecision.DOUBLE,
    verification: VerificationSample = VERIFICATION_SAMPLE,
) -> tuple[ModelInference, _FakeClassifier, _FakeSink]:
    classifier, sink = _FakeClassifier(answer, precision), _FakeSink()
    use_case = ModelInference(
        _FakeTable(notes),
        _FakePredictions(items),
        _FakeModel(classifier),
        sink,
        CostMeasurement(
            clock or _FakeClock(),
            plan,
            hardware=Mock(
                observe=Mock(
                    return_value=nullcontext(
                        SimpleNamespace(
                            hardware=training_manifest().hardware,
                            measurement=lambda: GpuMeasurement(seconds=0.0, devices=()),
                        )
                    )
                )
            ),
            package_energy=Mock(read_joules=Mock(return_value=None)),
            threads=Mock(limit=Mock(return_value=nullcontext())),
            thread_count=2,
            random_source=Random,
        ),
        thresholds=dict.fromkeys(Diagnosis, 0.3),
        verification=verification,
        sampled_batch=False,
    )
    return use_case, classifier, sink


def test_classifies_only_held_out_notes() -> None:
    """Text zprávy mimo odloženou část se do klasifikátoru nedostane."""
    use_case, classifier, _ = _use_case()

    use_case.run()

    assert classifier.calls == [
        ("text c",),
        ("text c", "text a"),
        ("text c", "text a"),
        ("text a",),
    ]


def test_mismatch_raises_and_writes_nothing() -> None:
    """Nesoulad s tréninkem vyhodí chybu a predikce se nezapíší."""
    wrong = (Classification(predicted=True, score=9.0), ANSWER[1])
    use_case, _, sink = _use_case(answer=wrong)

    with pytest.raises(ModelMismatchError, match=r"Nesoulad u 1\. predikce z 2:"):
        use_case.run()

    assert sink.written == []


def test_held_out_note_without_text_raises() -> None:
    """Odložená zpráva bez textu v tabulce je neplatný vstup."""
    use_case, classifier, sink = _use_case(notes=NOTES[:2])

    with pytest.raises(
        InvalidInputError,
        match="Počet odložených zpráv bez textu ve vstupní tabulce: 1",
    ):
        use_case.run()

    assert classifier.calls == []
    assert sink.written == []


def test_empty_predictions_raise() -> None:
    """Prázdný soubor predikcí není co ověřit."""
    use_case, _, sink = _use_case(items=(), answer=())

    with pytest.raises(InvalidInputError, match="není co ověřit"):
        use_case.run()

    assert sink.written == []


def test_missing_texts_report_only_count() -> None:
    """Dva chybějící texty ze tří syntetických zpráv neprozradí identifikátory."""
    items = tuple(prediction(f"9000000{index}-DS-1", score=0.5) for index in (1, 2, 3))
    notes = (InputNote("90000001-DS-1", 90000001, Language.EN, "text", frozenset()),)
    use_case, classifier, sink = _use_case(notes=notes, items=items)

    with pytest.raises(InvalidInputError) as raised:
        use_case.run()

    message = str(raised.value)
    assert "2" in message
    assert "9000000" not in message
    assert "DS-" not in message
    assert classifier.calls == []
    assert sink.written == []


def test_writes_reloaded_predictions_in_training_order() -> None:
    """Inference zachová metadata a pořadí, skóre však pocházejí z načteného modelu."""
    items = (*HELD_OUT, prediction("2-DS-1", score=2.0))
    answer = (*ANSWER, Classification(predicted=True, score=2.0 + 1e-12))
    use_case, classifier, sink = _use_case(items=items, answer=answer)

    result = use_case.run()

    assert classifier.calls == [
        ("text c",),
        ("text c", "text a", "text b"),
        ("text c", "text a", "text b"),
        ("text a",),
    ]
    assert result.predictions == (*HELD_OUT, replace(items[2], score=2.0 + 1e-12))
    assert sink.written == [result.predictions]


def test_verifies_seeded_sample_in_training_order() -> None:
    """Vzorek pěti zpráv ověří obě diagnózy a zachová obrácené pořadí tréninku."""
    items = tuple(
        replace(
            prediction(
                note.note_id,
                score=-7.0 if note.note_id == "1-DS-1" else 1.5,
                diagnosis=diagnosis,
            ),
            predicted=note.note_id != "1-DS-1",
        )
        for note in reversed(TWENTY_NOTES)
        for diagnosis in (Diagnosis.CKD, Diagnosis.DIABETES)
    )
    use_case, classifier, sink = _use_case(
        notes=TWENTY_NOTES,
        items=items,
        answer=(ANSWER[0],) * 20,
        verification=VerificationSample(notes=5, seed=0),
    )

    result = use_case.run()

    assert classifier.calls[0] == ("t19",)
    assert classifier.calls[1] == ("t18", "t11", "t07", "t06", "t04")
    assert classifier.calls[2] == tuple(f"t{i:02}" for i in reversed(range(20)))
    assert [(item.note_id, item.diagnosis) for item in sink.written[0]] == [
        (note_id, diagnosis)
        for note_id in ("19-DS-1", "12-DS-1", "8-DS-1", "7-DS-1", "5-DS-1")
        for diagnosis in (Diagnosis.CKD, Diagnosis.DIABETES)
    ]
    assert result.agreement.max_score_difference == pytest.approx(0.0, abs=0.0)
    assert result.batch.notes == 20


def test_measures_batch_and_three_samples_after_warmup() -> None:
    """Dávka trvá 1 s, vzorky 0,1 / 0,3 / 0,2 s; warmup se nepočítá."""
    items = (*HELD_OUT, prediction("2-DS-1", score=2.0))
    answer = (*ANSWER, Classification(predicted=True, score=2.0))
    clock = _FakeClock(
        iter([
            -10.0,
            -8.0,
            -7.5,
            -7.25,
            -1.0,
            0.0,
            0.0,
            0.1,
            0.125,
            0.425,
            0.425,
            0.625,
        ])
    )
    use_case, classifier, sink = _use_case(
        items=items,
        answer=answer,
        clock=clock,
        plan=LatencyPlan(warmup=2, samples=3, seed=0),
    )

    result = use_case.run()

    assert result.cold_start.load_seconds == pytest.approx(2.0, abs=0.0, rel=0.0)
    assert result.cold_start.first_call_seconds == pytest.approx(0.25, abs=0.0, rel=0.0)
    assert result.parameters == 42
    assert result.latency.samples == 3
    assert result.latency.p50_seconds == pytest.approx(0.2)
    assert result.latency.p95_seconds == pytest.approx(0.3)
    assert result.batch.notes == len(items)
    assert result.batch.seconds == pytest.approx(1.0)
    assert classifier.calls == [
        ("text c",),
        ("text c", "text a", "text b"),
        ("text c",),
        ("text a",),
        ("text c", "text a", "text b"),
        ("text a",),
        ("text b",),
        ("text c",),
    ]
    assert sink.written == [result.predictions]


def test_warmup_cycles_and_samples_stop_at_note_count() -> None:
    """Pět zahřívacích volání cyklí dvě zprávy, měření použije každou jen jednou."""
    use_case, classifier, _ = _use_case(plan=LatencyPlan(warmup=5, samples=100, seed=0))

    result = use_case.run()

    assert result.latency.samples == len(HELD_OUT)
    assert result.batch.notes == len(HELD_OUT)
    assert classifier.calls == [
        ("text c",),
        ("text c", "text a"),
        ("text c",),
        ("text a",),
        ("text c",),
        ("text a",),
        ("text c",),
        ("text c", "text a"),
        ("text a",),
        ("text c",),
    ]


def test_five_diagnoses_are_paired_by_key_and_each_text_measured_once() -> None:
    """Promíchané diagnózy opakované zprávy nevynásobí dávku ani latence."""
    items = tuple(
        prediction(note_id, score=score, diagnosis=d)
        for d in reversed(Diagnosis)
        for note_id, score in (("3-DS-1", 1.5), ("1-DS-1", -0.5))
    )
    use_case, classifier, sink = _use_case(
        items=items, plan=LatencyPlan(warmup=2, samples=100, seed=0)
    )
    result = use_case.run()
    assert result.predictions == items
    assert sink.written == [items]
    assert result.batch.notes == result.latency.samples == 2
    assert classifier.calls == [
        ("text c",),
        ("text c", "text a"),
        ("text c",),
        ("text a",),
        ("text c", "text a"),
        ("text a",),
        ("text c",),
    ]


def test_duplicate_prediction_key_is_refused() -> None:
    """Duplicita nesmí být při párování potichu přepsána."""
    use_case, classifier, sink = _use_case(items=(HELD_OUT[0], HELD_OUT[0]))
    with pytest.raises(InvalidInputError, match="Opakovaná predikce"):
        use_case.run()
    assert classifier.calls == []
    assert sink.written == []


def test_missing_diagnosis_is_model_mismatch() -> None:
    """Chybějící diagnóza načteného modelu je nesoulad modelu, nikoli KeyError."""
    use_case, _, sink = _use_case()
    model = Mock()
    model.load.return_value.classify.return_value = ({}, {})
    with pytest.raises(ModelMismatchError, match="chybí klasifikace"):
        replace(use_case, model=model).run()
    assert sink.written == []


@pytest.mark.parametrize(
    ("seed", "expected"),
    [
        (0, ["t12", "t13", "t01", "t08", "t15"]),
        (1, ["t04", "t18", "t02", "t08", "t03"]),
    ],
)
def test_latency_samples_seeded_random_notes(seed: int, expected: list[str]) -> None:
    """Pevné vzorky pocházejí z nezávislé sondy Random.sample v Pythonu 3.13."""
    items = tuple(prediction(note.note_id, score=1.5) for note in TWENTY_NOTES)
    use_case, classifier, _ = _use_case(
        notes=TWENTY_NOTES,
        items=items,
        answer=(ANSWER[0],) * 20,
        plan=LatencyPlan(warmup=0, samples=5, seed=seed),
    )
    use_case.run()
    assert [call[0] for call in classifier.calls[3:]] == expected


def _recorded_run() -> tuple[list[object], InferenceResult]:
    events: list[object] = []
    use_case, classifier, _ = _use_case(
        notes=tuple(
            InputNote(f"{i + 1}-DS-1", i + 1, Language.EN, str(i), frozenset())
            for i in range(5)
        ),
        items=tuple(prediction(f"{i + 1}-DS-1", score=1.5) for i in range(5)),
        answer=(ANSWER[0],) * 5,
        plan=LatencyPlan(warmup=2, samples=3, seed=0),
    )
    load = use_case.model.load

    def recorded_load() -> TextClassifier:
        events.append("load")
        return load()

    classify = classifier.classify

    def recorded_classify(
        texts: Sequence[str],
    ) -> tuple[Mapping[Diagnosis, Classification], ...]:
        events.append(("classify", len(texts)))
        return classify(texts)

    @contextmanager
    def thread_limit(count: int) -> Generator[None]:
        events.append(("threads", count))
        try:
            yield
        finally:
            events.append("threads-end")

    measurements = iter((
        GpuMeasurement(seconds=0.5, devices=()),
        GpuMeasurement(seconds=1.0, devices=()),
    ))

    @contextmanager
    def observe() -> Generator[SimpleNamespace]:
        events.append("hardware")
        measurement = next(measurements)
        try:
            yield SimpleNamespace(
                hardware=training_manifest().hardware,
                measurement=lambda: measurement,
            )
        finally:
            events.append("hardware-end")

    def now(name: str, values: Iterator[float]) -> float:
        events.append(name)
        return next(values)

    classifier.classify = Mock(side_effect=recorded_classify)
    energies = iter([1000.0, 1450.0])
    result = replace(
        use_case,
        model=SimpleNamespace(load=recorded_load),
        measurement=replace(
            use_case.measurement,
            threads=SimpleNamespace(limit=thread_limit),
            hardware=SimpleNamespace(observe=observe),
            clock=SimpleNamespace(now=lambda: now("perf", repeat(0.0))),
            package_energy=SimpleNamespace(read_joules=lambda: now("energy", energies)),
        ),
    )
    return events, result.run()


def test_cold_start_precedes_verification_and_measurement() -> None:
    """Načtení a první volání předcházejí ověření i měření zahřátého modelu."""
    events, _ = _recorded_run()
    assert events[:12] == [
        "hardware",
        "perf",
        "load",
        "perf",
        ("threads", 2),
        "perf",
        ("classify", 1),
        "perf",
        "threads-end",
        "hardware-end",
        ("classify", 5),
        ("threads", 2),
    ]
    assert events[-1] == "threads-end"
    assert (
        sum(isinstance(event, tuple) and event[0] == "classify" for event in events)
        == 8
    )


def test_hardware_window_covers_only_the_measured_batch() -> None:
    """Okno energie obaluje právě dávku, obě čtení hodin a obě čtení čítače pouzdra."""
    events, _ = _recorded_run()
    events = events[10:]
    start, end = events.index("hardware"), events.index("hardware-end")
    assert events[start + 1 : end] == [
        "energy",
        "perf",
        ("classify", 5),
        "perf",
        "energy",
    ]
    assert events[2:start] == [("classify", 1)] * 2
    assert events[end + 1 : -1] == ["perf", ("classify", 1), "perf"] * 3


def test_result_carries_hardware_and_batch_gpu_measurement() -> None:
    """Výsledek nese hardware a odliší okna 0,5 s studeného startu a 1 s dávky."""
    _, result = _recorded_run()
    assert result.hardware == training_manifest().hardware
    assert result.cold_start.gpu.seconds == pytest.approx(0.5, abs=0.0, rel=0.0)
    assert result.gpu.seconds == pytest.approx(1.0, abs=0.0, rel=0.0)


def test_batch_package_energy_from_counter() -> None:
    """Odečty 1000 a 1450 J dávají energii pouzdra 450 J."""
    _, result = _recorded_run()
    assert result.batch.cpu_package_joules == pytest.approx(450.0)


def test_missing_package_counter_logs_warning(caplog: pytest.LogCaptureFixture) -> None:
    """Chybějící čítač zůstane nezměřený a use case vydá varování."""
    use_case, _, _ = _use_case()
    assert use_case.run().batch.cpu_package_joules is None
    assert (
        "Energie pouzdra CPU nezměřena: čítač RAPL na tomto stroji není." in caplog.text
    )


def test_borderline_label_is_written_for_single_precision() -> None:
    """Odchylka 6e-5 přes práh projde pro float32 a zapíše nový label."""
    item = replace(HELD_OUT[0], score=0.29995, predicted=False)
    use_case, _, sink = _use_case(
        items=(item,),
        answer=(Classification(predicted=True, score=0.30001),),
        precision=ScorePrecision.SINGLE,
    )
    result = use_case.run()
    assert result.agreement.borderline_labels == 1
    assert sink.written == [(replace(item, predicted=True, score=0.30001),)]


def test_borderline_label_is_refused_for_double_precision() -> None:
    """Odchylka 6e-5 přes práh neprojde pro float64 a nic nezapíše."""
    item = replace(HELD_OUT[0], score=0.29995, predicted=False)
    use_case, _, sink = _use_case(
        items=(item,),
        answer=(Classification(predicted=True, score=0.30001),),
        precision=ScorePrecision.DOUBLE,
    )
    with pytest.raises(ModelMismatchError):
        use_case.run()
    assert sink.written == []


def test_lemmatization_is_inside_measured_calls() -> None:
    """Pět zpráv stojí 5 x (2 + 1) sekund včetně živé lemmatizace."""
    elapsed = [0.0]

    def lemmatize(text: str) -> str:
        elapsed[0] += 2.0
        return f"lemma:{text}"

    use_case, classifier, _ = _use_case(
        notes=TWENTY_NOTES,
        items=tuple(prediction(note.note_id, score=1.5) for note in TWENTY_NOTES),
        answer=(ANSWER[0],) * 20,
        plan=LatencyPlan(warmup=0, samples=5, seed=0),
    )
    classify = classifier.classify

    def timed_classify(
        texts: Sequence[str],
    ) -> tuple[Mapping[Diagnosis, Classification], ...]:
        elapsed[0] += len(texts)
        return classify(texts)

    classifier.classify = Mock(side_effect=timed_classify)
    step = replace(
        use_case,
        model=LemmatizedModel(
            use_case.model, Mock(load=Mock(return_value=Mock(lemmatize=lemmatize)))
        ),
        sampled_batch=True,
        measurement=replace(use_case.measurement, clock=Mock(now=lambda: elapsed[0])),
    )
    result = step.run()
    assert result.batch.notes == 5
    assert result.batch.seconds == pytest.approx(15.0, rel=0, abs=0)
    assert result.latency.p50_seconds == pytest.approx(3.0, rel=0, abs=0)
    assert result.cold_start.first_call_seconds == pytest.approx(3.0, rel=0, abs=0)
    assert result.parameters == 42
    assert all(text.startswith("lemma:") for call in classifier.calls for text in call)
    batch = classifier.calls[2]
    assert set(batch) == {call[0] for call in classifier.calls[3:]}
    classifier.calls.clear()
    step.run()
    assert classifier.calls[2] == batch
