"""Orchestrace doladění stupně a jeho provenance."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mediparse.application.language_table import LanguageTable
from mediparse.application.stage_refinement import StageRefinement
from mediparse.application.stage_tuning_run import stage_normalizations
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.language import Language
from mediparse.domain.model_input import TextForm, ensure_text_form
from mediparse.domain.run_manifest import (
    RefinementCandidate,
    StageRefinementManifest,
    ensure_lineage,
)
from mediparse.domain.stage_refinement import widen
from mediparse.domain.stage_tuning import BRANCH_KEY, stage_candidates

if TYPE_CHECKING:
    from mediparse.application.ports.provenance import ManifestSink
    from mediparse.application.ports.stage import StageRefinementInputs, StageServices

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class StageRefinementRun:
    """Načtení vstupů, výpočet a zápis provenance doladění."""

    language: Language
    text_form: TextForm
    inputs: StageRefinementInputs
    services: StageServices
    manifest: ManifestSink[StageRefinementManifest]

    def run(self) -> None:
        """Provede běh stupně a zapíše manifest.

        Raises:
            InvalidInputError: Rozšíření prostoru není platné.
        """
        ensure_text_form(self.language, self.text_form)
        inputs = self.inputs.read()
        candidates = stage_candidates(inputs.screening.value)
        services = self.services
        corpus = services.corpora.load(
            language=self.language,
            lemmatized=self.text_form.lemmatized,
            strip_diagnostic_sections=inputs.stage.value.strip_diagnostic_sections,
        )
        normalizations = stage_normalizations(
            services.normalizations, inputs.stage.value
        )
        ensure_lineage(
            inputs.screening_manifest.value,
            {
                "config_sha256": inputs.stage.sha256,
                "results_sha256": inputs.screening.sha256,
                # Český korpus má jiný otisk; společný split hlídá split_sha256.
                **(
                    {"dataset_sha256": corpus.dataset_sha256}
                    if self.language is Language.EN
                    else {}
                ),
                "split_sha256": corpus.split.read().split.sha256(),
                "diagnostic_strip": corpus.strip,
                "text_normalization": normalizations,
                "best_trial": candidates[0].number,
            },
            subject="Manifest předkola neodpovídá vstupům doladění",
        )
        try:
            config = widen(inputs.stage.value, inputs.refinement.value).for_text_form(
                self.text_form
            )
        except ValueError as error:
            msg = f"Config doladění {inputs.refinement.source}: {error}"
            raise InvalidInputError(msg) from error
        normalizations = stage_normalizations(services.normalizations, config)
        environment = services.environments.prepare(config)
        with services.hardware.observe() as observed:
            scorer = services.workspace.scorer(config, environment, normalizations)
            progress = services.workspace.progress(corpus.dataset_sha256, environment)
            report = StageRefinement(
                table=LanguageTable(corpus.table, self.language),
                split=corpus.split,
                partitioner=services.partitioner,
                searches=services.searches,
                scorer=scorer,
                progress=progress,
                clock=services.clock,
            ).run(
                config,
                inputs.refinement.value,
                inputs.screening.value,
                inputs.matrix.value.tuning_trials,
            )
        first, second = (
            RefinementCandidate(
                stage_trial=candidate.number,
                branch=str(candidate.params[BRANCH_KEY]),
                params=dict(candidate.params),
                stage_macro_f1=candidate.value,
                check_macro_f1=check.value,
            )
            for candidate, check in zip(candidates, report.checks, strict=True)
        )
        outputs = progress.outputs()
        description = services.searches.describe(report.study)
        self.manifest.write(
            StageRefinementManifest(
                language=self.language,
                lemmas_sha256=corpus.lemmas_sha256,
                jobs=services.workspace.jobs,
                encoders=config.encoders,
                dataset_sha256=corpus.dataset_sha256,
                stage_config_sha256=inputs.stage.sha256,
                refinement_config_sha256=inputs.refinement.sha256,
                matrix_sha256=inputs.matrix.sha256,
                stage_manifest_sha256=inputs.screening_manifest.sha256,
                stage_results_sha256=inputs.screening.sha256,
                split_seed=report.split_config.seed,
                split_folds=report.split_config.folds,
                split_sha256=report.split_sha256,
                seed=config.seed,
                folds=inputs.stage.value.folds,
                tuning_trials=inputs.matrix.value.tuning_trials,
                random_startup_trials=inputs.refinement.value.random_startup_trials,
                candidates=(first, second),
                best_trial=report.best.number,
                best_params=dict(report.best.params),
                best_macro_f1=report.best.value,
                completed_trials=report.completed_trials,
                nonconverged_trials=report.nonconverged_trials,
                sampler=description.sampler,
                pruner=description.pruner,
                seconds=report.seconds,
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
            "Doladění stupně: %d pokusů, vítěz %d (%s), čas %.3f s.",
            report.completed_trials,
            report.best.number,
            report.study.branches[0].name,
            report.seconds,
        )
