"""Doladění stupně mimo Snakemake.

Vstupy konfigurace jsou v config/, řádková data pod --data (resources/mimic),
agregáty pod --results (results).
Scratch lze přesměrovat na rychlý disk pomocí --scratch.
Spuštění z kořene repa:

pixi run --frozen mediparse-stage-refinement classical --jobs 4
pixi run --frozen mediparse-stage-refinement classical --language cs --text-form lemmas --jobs 4
pixi run --frozen mediparse-stage-refinement classical --text-form original --jobs 4

Nad MIMIC spouští jen uživatel.
"""

from __future__ import annotations

import os
from functools import partial
from pathlib import Path

from mediparse.application.stage_refinement_run import StageRefinementRun
from mediparse.domain.language import Language
from mediparse.domain.model_input import TextForm
from mediparse.entrypoints.cli import (
    DataOption,
    ResultsOption,
    command,
    configure_logging,
    invoke,
    refusing_invalid_input,
)
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.entrypoints.model_corpus import FileModelCorpora, checkpoint_key
from mediparse.entrypoints.stage_composition import (
    SklearnStageWorkspace,
    StageProcess,
    check_work_paths,
    stage_services,
)
from mediparse.entrypoints.stage_paths import (
    JobsOption,
    LanguageOption,
    ScratchOption,
    StageArgument,
    StageRefinementPaths,
    TextFormOption,
)
from mediparse.infrastructure.data_access_guard import check_inputs_access
from mediparse.infrastructure.diagnosis_candidates_file import CandidatesNormalizations
from mediparse.infrastructure.json_file import JsonModelFile
from mediparse.infrastructure.perf_clock import PerfCounterClock
from mediparse.infrastructure.repository_layout import DATA_ROOT, RESULTS_ROOT
from mediparse.infrastructure.source_revision import revision_source
from mediparse.infrastructure.stage_inputs import RefinementFiles
from mediparse.infrastructure.stage_trials_table import ParquetStageCheckpoint


def main() -> ExitCode:
    """Spustí příkaz s konvenčními cestami.

    Returns:
        Návratový kód kroku.
    """
    configure_logging()
    return invoke(_command, description=__doc__)


@command
def _command(  # ruff: ignore[too-many-arguments]
    stage: StageArgument,
    *,
    data: DataOption = DATA_ROOT,
    results: ResultsOption = RESULTS_ROOT,
    scratch: ScratchOption = None,
    jobs: JobsOption = 3,
    language: LanguageOption = Language.EN,
    text_form: TextFormOption = TextForm.DICTIONARY,
) -> ExitCode:
    """Sestaví cesty a předá běh kroku.

    Returns:
        Návratový kód kroku.
    """
    return run(
        paths=StageRefinementPaths.by_convention(
            stage=stage,
            data=data,
            results=results,
            scratch=scratch,
            language=language,
            text_form=text_form,
        ),
        process=StageProcess(
            environ=os.environ,
            revision=revision_source(os.environ, Path.cwd()),
            clock=PerfCounterClock(),
        ),
        jobs=jobs,
    )


@refusing_invalid_input
def run(
    paths: StageRefinementPaths, process: StageProcess, *, jobs: int = 1
) -> ExitCode:
    """Ověří přístup a cesty, složí adaptéry a spustí use case.

    Returns:
        OK po dokončení, REFUSED při neplatných vstupech či nepovoleném přístupu.
    """
    check_inputs_access(process.environ, paths.corpus.data)
    check_work_paths(
        scratch=paths.scratch, embeddings=paths.embeddings, checkpoint=paths.checkpoint
    )
    StageRefinementRun(
        language=paths.language,
        text_form=paths.text_form,
        inputs=RefinementFiles(
            config=paths.config,
            refinement=paths.refinement,
            matrix=paths.matrix,
            stage_results=paths.stage_results,
            stage_manifest=paths.stage_manifest,
        ),
        services=stage_services(
            process,
            corpora=FileModelCorpora(paths.corpus),
            normalizations=CandidatesNormalizations(paths.corpus.candidates),
            workspace=SklearnStageWorkspace(
                embeddings=paths.embeddings,
                scratch=paths.scratch,
                encoders=process.encoders,
                jobs=jobs,
                checkpoint_key=partial(
                    checkpoint_key,
                    paths.config,
                    paths.corpus,
                    extra=(
                        paths.refinement,
                        paths.matrix,
                        paths.stage_results,
                        paths.stage_manifest,
                        *((paths.corpus.lemmas,) if paths.text_form.lemmatized else ()),
                    ),
                ),
                checkpoint=lambda key: ParquetStageCheckpoint(
                    paths.checkpoint, key, paths.out, paths.predictions
                ),
            ),
        ),
        manifest=JsonModelFile(paths.manifest),
    ).run()
    return ExitCode.OK
