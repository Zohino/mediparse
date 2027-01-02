"""Orchestrace inference uloženého modelu a záznam měřených nákladů."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mediparse.application.cost_measurement import CostMeasurement
from mediparse.application.lemmatized_model import LemmatizedModel
from mediparse.application.model_inference import ModelInference
from mediparse.application.trained_corpus import trained_corpus
from mediparse.domain.costs import InferenceCosts, ModelSize
from mediparse.domain.model_inference import VERIFICATION_SAMPLE
from mediparse.domain.run_manifest import InferenceManifest

if TYPE_CHECKING:
    from collections.abc import Callable
    from random import Random

    from mediparse.application.ports.corpus import Lemmatizers
    from mediparse.application.ports.experiment import (
        Clock,
        CpuPackageEnergy,
        HardwareObserver,
        InputTables,
        MeasurementThreads,
        ModelSource,
        PredictionSink,
        PredictionSource,
    )
    from mediparse.application.ports.provenance import (
        Artifact,
        EnvironmentPreparation,
        LoadedInput,
        ManifestSink,
        SizedArtifact,
    )
    from mediparse.domain.measurement_protocol import MeasurementProtocol
    from mediparse.domain.representation import Device
    from mediparse.domain.run_manifest import RunManifest

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelInferenceRun:
    """Příprava vstupů a ověření inference proti predikcím tréninku."""

    training: LoadedInput[RunManifest]
    protocol: LoadedInput[MeasurementProtocol]
    inference_file: Artifact
    environment: EnvironmentPreparation[RunManifest]
    manifest: ManifestSink[InferenceManifest]
    predictions_file: Artifact
    tables: InputTables
    predictions: PredictionSource
    model: ModelSource
    lemmatizers: Lemmatizers
    inference: PredictionSink
    clock: Clock
    hardware: HardwareObserver
    package_energy: CpuPackageEnergy
    threads: MeasurementThreads
    device: Device
    thread_count: int
    random_source: Callable[[int], Random]
    model_file: SizedArtifact
    costs: ManifestSink[InferenceCosts]

    def run(self) -> None:
        """Ověří predikce, zapíše náklady a manifest inference.

        Mimo referenční stroj zaloguje varování.

        Raises:
            InvalidInputError: Vstupy neodpovídají původu tréninku nebo chybí jeho knihovna.
        """
        training = self.training.read()
        protocol = self.protocol.read()
        corpus, predictions_digest = trained_corpus(
            training.value, self.tables, self.predictions_file
        )
        environment = self.environment.prepare(training.value)
        thread_count = min(self.thread_count, protocol.value.max_threads)
        table = corpus.table
        model = self.model
        if training.value.input.lemmatized:
            table = self.tables.load(
                lemmatized=False, strip_diagnostic_sections=False
            ).table
            # Import knihovny patří před studený start, který měří jen načtení modelu.
            model = LemmatizedModel(
                self.model, self.lemmatizers.prepare(training.value.language)
            )
        step = ModelInference(
            table=table,
            predictions=self.predictions,
            model=model,
            sampled_batch=training.value.input.lemmatized,
            inference=self.inference,
            measurement=CostMeasurement(
                clock=self.clock,
                plan=protocol.value.latency,
                hardware=self.hardware,
                package_energy=self.package_energy,
                threads=self.threads,
                thread_count=thread_count,
                random_source=self.random_source,
            ),
            thresholds=training.value.thresholds,
            verification=VERIFICATION_SAMPLE,
        )
        inferred = step.run()
        self.costs.write(
            InferenceCosts(
                size=ModelSize(
                    file_bytes=self.model_file.size_bytes(),
                    parameters=inferred.parameters,
                ),
                cold_start=inferred.cold_start,
                plan=protocol.value.latency,
                training_manifest_sha256=training.sha256,
                threads=thread_count,
                device=self.device,
                latency=inferred.latency,
                batch=inferred.batch,
                hardware=inferred.hardware,
                gpu=inferred.gpu,
            ),
        )
        self.manifest.write(
            InferenceManifest(
                training_manifest_sha256=training.sha256,
                model_files_sha256=self.model_file.sha256(),
                predictions_sha256=predictions_digest,
                inference_sha256=self.inference_file.sha256(),
                borderline_labels=inferred.agreement.borderline_labels,
                max_score_difference=inferred.agreement.max_score_difference,
                dataset_sha256=corpus.dataset_sha256,
                lemmas_sha256=corpus.lemmas_sha256,
                diagnostic_strip=corpus.strip,
                # Otisk protokolu měření; přejmenování pole by změnilo otisk kódu tréninku a vynutilo přetrénování.
                decision_rule_sha256=protocol.sha256,
                environment=environment,
            )
        )
        if not protocol.value.is_reference_machine(inferred.hardware):
            logger.warning(
                "Inference neběží na referenčním stroji protokolu měření; latence a energie nejsou srovnatelné s měřeními na referenčním stroji."
            )
        logger.info(
            "Uložený model %s odpovídá tréninku, ověřených predikcí: %d, přehozených labelů u prahu: %d, největší rozdíl skóre: %.1e.",
            self.model_file.source,
            len(inferred.predictions),
            inferred.agreement.borderline_labels,
            inferred.agreement.max_score_difference,
        )
