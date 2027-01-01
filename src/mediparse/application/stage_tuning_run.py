"""Orchestrace ladění stupně a jeho provenance."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mediparse.application.language_table import LanguageTable
from mediparse.application.stage_tuning import StageTuning
from mediparse.domain.language import Language
from mediparse.domain.run_manifest import StageTuningManifest

if TYPE_CHECKING:
    from mediparse.application.ports.experiment import TextNormalizations
    from mediparse.application.ports.provenance import LoadedInput, ManifestSink
    from mediparse.application.ports.stage import StageServices
    from mediparse.domain.clinical_text import TextNormalization
    from mediparse.domain.stage_tuning import StageTuningConfig

logger = logging.getLogger(__name__)


def stage_normalizations(
    normalizations: TextNormalizations, config: StageTuningConfig
) -> dict[str, TextNormalization | None]:
    """Načte slovníky reprezentací společné pro scorer i manifest.

    Returns:
        Normalizace podle jména reprezentace.
    """
    return {
        name: normalizations.load(level)
        for name, level in config.text_preprocessing.items()
    }


@dataclass(frozen=True)
class StageTuningRun:
    """Načtení vstupů, výpočet a zápis provenance ladění."""

    inputs: LoadedInput[StageTuningConfig]
    services: StageServices
    manifest: ManifestSink[StageTuningManifest]

    def run(self) -> None:
        """Provede běh stupně a zapíše manifest."""
        loaded = self.inputs.read()
        config = loaded.value
        services = self.services
        environment = services.environments.prepare(config)
        corpus = services.corpora.load(
            language=Language.EN,
            lemmatized=False,
            strip_diagnostic_sections=config.strip_diagnostic_sections,
        )
        normalizations = stage_normalizations(services.normalizations, config)
        with services.hardware.observe() as observed:
            search = services.searches.create(config)
            scorer = services.workspace.scorer(config, environment, normalizations)
            progress = services.workspace.progress(corpus.dataset_sha256, environment)
            report = StageTuning(
                table=LanguageTable(corpus.table, Language.EN),
                split=corpus.split,
                partitioner=services.partitioner,
                search=search,
                scorer=scorer,
                progress=progress,
                clock=services.clock,
            ).run(config)
        outputs = progress.outputs()
        description = services.searches.describe(config)
        self.manifest.write(
            StageTuningManifest(
                jobs=services.workspace.jobs,
                encoders=config.encoders,
                dataset_sha256=corpus.dataset_sha256,
                config_sha256=loaded.sha256,
                split_seed=report.split_config.seed,
                split_folds=report.split_config.folds,
                split_sha256=report.split_sha256,
                seed=config.seed,
                trials=config.trials,
                random_startup_trials=config.random_startup_trials,
                completed_trials=report.completed_trials,
                nonconverged_trials=report.nonconverged_trials,
                best_trial=report.best.number,
                best_branch=config.branch(report.best.params).name,
                best_params=dict(report.best.params),
                best_macro_f1=report.best.value,
                sampler=description.sampler,
                pruner=description.pruner,
                seconds=report.seconds,
                sample_notes=report.sample_notes,
                sample_patients=report.sample_patients,
                development_notes=report.development_notes,
                development_patients=report.development_patients,
                results_sha256=outputs.results_sha256,
                predictions_sha256=outputs.predictions_sha256,
                diagnostic_strip=corpus.strip,
                text_preprocessing=config.text_preprocessing,
                text_normalization=normalizations,
                environment=environment,
                hardware=observed.hardware,
            ),
        )
        logger.info(
            "Ladění stupně: %d pokusů, vítěz %d (%s), čas %.3f s.",
            report.completed_trials,
            report.best.number,
            config.branch(report.best.params).name,
            report.seconds,
        )
