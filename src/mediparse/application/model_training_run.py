"""Orchestrace tréninku modelu a zápis jeho provenance a nákladů."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from mediparse.application.language_table import LanguageTable
from mediparse.application.model_training import ModelTraining
from mediparse.application.ports.experiment import ScoringModel
from mediparse.domain.costs import TrainingCosts
from mediparse.domain.run_manifest import RunManifest, ensure_refinement_lineage
from mediparse.domain.training import TrainingConfig

if TYPE_CHECKING:
    from mediparse.application.ports.experiment import (
        BranchTrainer,
        HardwareObserver,
        ModelCorpora,
        ModelStore,
        PatientPartitioner,
        PredictionSink,
        TextNormalizations,
    )
    from mediparse.application.ports.provenance import (
        Artifact,
        LoadedInput,
        ManifestSink,
    )
    from mediparse.domain.clinical_text import TextNormalization
    from mediparse.domain.environment import Environment
    from mediparse.domain.identity import Fold, RowId
    from mediparse.domain.matrix import ExperimentMatrix
    from mediparse.domain.run_manifest import StageRefinementManifest
    from mediparse.domain.stage_tuning import Branch, StageNetwork, StageTuningConfig
    from mediparse.domain.training import TrainingSettings

logger = logging.getLogger(__name__)


class TrainingEnvironment(Protocol):
    """Provenance knihoven a zařízení skutečně vybrané větve."""

    def capture(self, stage: StageTuningConfig, branch: Branch) -> Environment:
        """Ověří prostředí vybrané větve a vrátí jeho provenance."""


class ClassifierTrainers[C: ScoringModel](Protocol):
    """Továrna trenérů podle pevných parametrů a configu stupně."""

    def create(
        self,
        config: TrainingConfig,
        branch: Branch,
        normalization: TextNormalization | None,
        network: StageNetwork | None,
    ) -> BranchTrainer[C]:
        """Složí trenéra podle konfigurace a normalizace."""


@dataclass(frozen=True)
class ModelTrainingRun[C: ScoringModel]:
    """Příprava korpusu a trénink klasifikátoru se záznamem běhu."""

    row_id: RowId
    fold: Fold
    settings: LoadedInput[TrainingSettings]
    matrix: LoadedInput[ExperimentMatrix]
    refinement: LoadedInput[StageRefinementManifest]
    stage: LoadedInput[StageTuningConfig]
    partitioner: PatientPartitioner
    environment: TrainingEnvironment
    corpora: ModelCorpora
    normalizations: TextNormalizations
    trainers: ClassifierTrainers[C]
    store: ModelStore[C]
    predictions: PredictionSink
    hardware: HardwareObserver
    predictions_file: Artifact
    model_file: Artifact
    manifest_file: Artifact
    manifest: ManifestSink[RunManifest]
    costs: ManifestSink[TrainingCosts]

    def run(self) -> None:
        """Načte vstupy, ověří původ doladění, natrénuje model a zapíše provenance.

        Raises:
            InvalidInputError: Řádek nebo vstupy tréninku neodpovídají doladění.
        """
        settings = self.settings.read()
        matrix = self.matrix.read()
        refinement = self.refinement.read()
        stage = self.stage.read()
        row = matrix.value.row(self.row_id)
        config = stage.value.for_text_form(row.text_form).with_network_device(
            settings.value.network_device
        )
        branch = config.fixed_branch(refinement.value.best_params)
        training = TrainingConfig.for_row(
            row,
            fold=self.fold,
            settings=settings.value,
            parameters=refinement.value.best_params,
            tuned=branch.representation.text_preprocessing,
        )
        normalization = self.normalizations.load(training.input.text_preprocessing)
        trainer = self.trainers.create(training, branch, normalization, config.network)
        environment = self.environment.capture(config, branch)
        corpus = self.corpora.load(
            language=row.language,
            lemmatized=training.input.lemmatized,
            strip_diagnostic_sections=training.input.strip_diagnostic_sections,
        )
        data: dict[str, str | None] | None = None
        if settings.value.refinement_data == "same":
            data = {
                "dataset_sha256": corpus.dataset_sha256,
                "split_sha256": corpus.split.read().split.sha256(),
            }
            if row.ablation is None:
                # Ablace lemmatizace používá jiný vstup než hlavní řádek doladění.
                data["lemmas_sha256"] = corpus.lemmas_sha256
        ensure_refinement_lineage(
            refinement.value,
            language=row.language,
            stage_config_sha256=stage.sha256,
            tuning_trials=matrix.value.tuning_trials,
            text_preprocessing=config.text_preprocessing,
            data=data,
        )
        step = ModelTraining(
            table=LanguageTable(corpus.table, row.language),
            split=corpus.split,
            partitioner=self.partitioner,
            trainer=trainer,
            store=self.store,
            predictions=self.predictions,
        )
        with self.hardware.observe() as observed:
            report = step.run(training)
        self.manifest.write(
            RunManifest(
                language=row.language,
                row_id=training.row_id,
                fold=training.fold,
                stage=row.stage,
                ablation=row.ablation,
                tuning_trials=matrix.value.tuning_trials,
                refinement_sha256=refinement.sha256,
                dataset_sha256=corpus.dataset_sha256,
                predictions_sha256=self.predictions_file.sha256(),
                config_sha256=settings.sha256,
                parameters=training.parameters,
                thresholds=report.thresholds,
                validation_parts=training.validation_parts,
                stage_config_sha256=stage.sha256,
                best_epoch=report.best_epoch,
                converged=report.converged,
                seed=training.seed,
                split_seed=report.split_config.seed,
                split_folds=report.split_config.folds,
                split_sha256=report.split_sha256,
                diagnostic_strip=corpus.strip,
                input=training.input,
                lemmas_sha256=corpus.lemmas_sha256,
                text_normalization=normalization,
                model=branch.name,
                model_revision=None,
                tokenizer_revision=None,
                hardware=observed.hardware,
                environment=environment,
            ),
        )
        self.costs.write(
            TrainingCosts(
                training_manifest_sha256=self.manifest_file.sha256(),
                gpu=observed.measurement(),
            )
        )
        logger.info(
            "Model: %d fit, %d validačních a %d testovacích zpráv, best_epoch %s, uložen do %s.",
            report.fit_notes,
            report.validation_notes,
            report.test_notes,
            report.best_epoch,
            self.model_file.source,
        )
