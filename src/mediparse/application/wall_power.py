"""Orchestrace střídání klidu a zátěže s ručními odečty wattmetru."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from itertools import batched, cycle, pairwise
from typing import TYPE_CHECKING, Protocol

from mediparse.application.trained_corpus import (
    held_out_texts,
    trained_corpus,
)
from mediparse.domain.evaluation import ensure_unique_keys
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.measurement import gpu_energy_joules
from mediparse.domain.model_inference import ensure_predictions_present
from mediparse.domain.run_manifest import ensure_lineage
from mediparse.domain.wall_power import (
    PowerWindow,
    WallPower,
    deviation_ratio,
    net_power,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from contextlib import AbstractContextManager
    from random import Random

    from mediparse.application.ports.experiment import (
        Clock,
        HardwareObserver,
        InputTables,
        MeasurementThreads,
        ModelSource,
        PredictionSource,
    )
    from mediparse.application.ports.provenance import (
        Artifact,
        EnvironmentPreparation,
        LoadedInput,
        ManifestSink,
    )
    from mediparse.domain.environment import Hardware
    from mediparse.domain.measurement_protocol import MeasurementProtocol
    from mediparse.domain.representation import Device
    from mediparse.domain.run_manifest import InferenceManifest, RunManifest
    from mediparse.domain.total_cost import CostModel
    from mediparse.domain.wall_power import PowerPlan

logger = logging.getLogger(__name__)


class PowerMeter(Protocol):
    """Zdroj odečtu okamžitého příkonu ze zásuvky."""

    def read(self, label: str) -> float:
        """Vyžádá kladný příkon ve wattech pro daný okamžik."""


class Pause(Protocol):
    """Čekání do dalšího okamžiku plánu."""

    def sleep(self, seconds: float) -> None:
        """Pozastaví volajícího na daný počet sekund."""


class BackgroundLoad(Protocol):
    """Opakování výpočetního kroku na pozadí s propagací chyby."""

    def running(self, step: Callable[[], None]) -> AbstractContextManager[None]:
        """Opakuje krok po dobu otevřeného kontextu."""


@dataclass(frozen=True)
class WallPowerRun:
    """Kontrola příkonu jednoho uloženého modelu proti wattmetru."""

    training: LoadedInput[RunManifest]
    inference: LoadedInput[InferenceManifest]
    protocol: LoadedInput[MeasurementProtocol]
    cost_model: LoadedInput[CostModel]
    predictions_file: Artifact
    predictions: PredictionSource
    tables: InputTables
    model: ModelSource
    model_file: Artifact
    environment: EnvironmentPreparation[RunManifest]
    hardware: HardwareObserver
    clock: Clock
    cpu_clock: Clock
    threads: MeasurementThreads
    thread_count: int
    random_source: Callable[[int], Random]
    meter: PowerMeter
    pause: Pause
    load: BackgroundLoad
    plan: PowerPlan
    device: Device
    output: ManifestSink[WallPower]

    def run(self) -> None:
        """Ověří původ, změří sousední okna a zapíše veřejné srovnání."""
        training = self.training.read()
        protocol = self.protocol.read()
        cost_model = self.cost_model.read()
        watts = self._reference_watts(cost_model.value, protocol.value.reference_cpu)
        corpus, predictions_digest = trained_corpus(
            training.value, self.tables, self.predictions_file
        )
        model_digest = self.model_file.sha256()
        ensure_lineage(
            self.inference.read().value,
            {
                "training_manifest_sha256": training.sha256,
                "model_files_sha256": model_digest,
                "predictions_sha256": predictions_digest,
            },
            subject="Manifest inference neodpovídá měřenému modelu",
        )
        environment = self.environment.prepare(training.value)
        predictions = self.predictions.read()
        ensure_predictions_present(predictions)
        ensure_unique_keys(predictions)
        thread_count = min(self.thread_count, protocol.value.max_threads)
        idle, loads, hardware = self._measure(
            self._load_step(
                list(held_out_texts(corpus.table, predictions).values()), thread_count
            )
        )
        net = tuple(
            net_power(
                before,
                window,
                after,
                device=self.device,
                cost_model=cost_model.value,
                cpu_model=protocol.value.reference_cpu,
            )
            for (before, after), window in zip(pairwise(idle), loads, strict=True)
        )
        result = WallPower(
            row_id=training.value.row_id,
            fold=training.value.fold,
            device=self.device,
            threads=thread_count,
            plan=self.plan,
            cpu_watts_per_core=watts,
            idle=tuple(idle),
            load=tuple(loads),
            net=net,
            deviation_ratio=deviation_ratio(net),
            hardware=hardware,
            environment=environment,
            training_manifest_sha256=training.sha256,
            model_files_sha256=model_digest,
            predictions_sha256=predictions_digest,
            dataset_sha256=corpus.dataset_sha256,
            lemmas_sha256=corpus.lemmas_sha256,
            # Otisk protokolu měření; původní jméno zachovává otisk kódu tréninku.
            decision_rule_sha256=protocol.sha256,
            cost_model_sha256=cost_model.sha256,
        )
        self.output.write(result)
        if not protocol.value.is_reference_machine(hardware):
            logger.warning(
                "Kontrola wattmetrem neběží na referenčním stroji protokolu měření."
            )
        self._log_result(result)

    @staticmethod
    def _reference_watts(cost_model: CostModel, reference_cpu: str) -> float:
        watts = cost_model.cpu_watts_per_core.get(reference_cpu)
        if watts is None:
            msg = f"Model nákladů neobsahuje referenční procesor {reference_cpu}."
            raise InvalidInputError(msg)
        return watts

    @staticmethod
    def _log_result(result: WallPower) -> None:
        for repeat, power in enumerate(result.net, 1):
            logger.info(
                "Opakování %d: přírůstek zásuvky %.3f W, odhad %.3f W.",
                repeat,
                power.wall_watts,
                power.estimated_watts,
            )
        logger.info(
            "Poměr odchylky wattmetru vůči odhadu: %.4f.", result.deviation_ratio
        )

    def _load_step(self, texts: list[str], thread_count: int) -> Callable[[], None]:
        self.random_source(self.plan.seed).shuffle(texts)
        batches = cycle(batched(texts, self.plan.batch_notes, strict=False))
        classifier = self.model.load()

        def step() -> None:
            # Torch nastavuje limit pro volající vlákno, proto patří až sem.
            with self.threads.limit(thread_count):
                classifier.classify(next(batches))

        return step

    def _measure(
        self, step: Callable[[], None]
    ) -> tuple[list[PowerWindow], list[PowerWindow], Hardware]:
        step()
        first, hardware = self._window("klid 0")
        idle = [first]
        loads = []
        for repeat in range(1, self.plan.repeats + 1):
            with self.load.running(step):
                window, _ = self._window(f"zátěž {repeat}/{self.plan.repeats}")
                loads.append(window)
            window, _ = self._window(f"klid {repeat}/{self.plan.repeats}")
            idle.append(window)
        return idle, loads, hardware

    def _window(self, label: str) -> tuple[PowerWindow, Hardware]:
        logger.info("Okno %s: ustálení %s s.", label, self.plan.settle_seconds)
        self.pause.sleep(self.plan.settle_seconds)
        with self.hardware.observe() as observed:
            if self.device == "cuda" and not observed.hardware.gpus:
                msg = "Pro CUDA je nutné viditelné GPU pro měření NVML."
                raise InvalidInputError(msg)
            cpu_started = self.cpu_clock.now()
            started = self.clock.now()
            watts = []
            for index in range(1, self.plan.readings + 1):
                self.pause.sleep(
                    max(
                        0.0,
                        started + index * self.plan.interval_seconds - self.clock.now(),
                    )
                )
                watts.append(
                    self.meter.read(f"{label}, odečet {index}/{self.plan.readings}")
                )
            finished = self.clock.now()
            cpu_finished = self.cpu_clock.now()
        gpu = observed.measurement()
        energy = gpu_energy_joules(gpu) if gpu.devices else None
        if self.device == "cuda" and energy is None:
            msg = "Pro CUDA je nutné viditelné GPU s měřením energie NVML."
            raise InvalidInputError(msg)
        return PowerWindow(
            seconds=finished - started,
            cpu_seconds=cpu_finished - cpu_started,
            gpu_joules=energy,
            watts=tuple(watts),
        ), observed.hardware
