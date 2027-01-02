"""Sdílená syntetická příprava průchodu doladěním."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from mediparse.domain.language import Language
from mediparse.domain.model_input import TextForm
from mediparse.domain.stage_tuning import StageTuningConfig
from mediparse.entrypoints import stage_refinement, stage_tuning
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.entrypoints.stage_composition import StageProcess
from mediparse.infrastructure.note_table import ParquetNoteTable
from mediparse.infrastructure.split_table import ParquetSplitTable
from tests.screening_support import SHARED, notes
from tests.stage_support import StepClock, stage_config
from tests.support import (
    REPOSITORY_MATRIX,
    fixed_revision,
    mark_synthetic,
    repository_corpus,
)

if TYPE_CHECKING:
    from pathlib import Path


def refinement_paths(
    root: Path, *, strip_diagnostic_sections: bool = False
) -> stage_refinement.StageRefinementPaths:
    """Připraví syntetické předkolo a vstupy doladění.

    Returns:
        Cesty ke vstupům a výstupům doladění.
    """
    mark_synthetic(root)
    corpus = repository_corpus(root / "cohort.parquet", root / "split.parquet")
    ParquetNoteTable(corpus.cohort).write(notes(visits=10))
    ParquetSplitTable(corpus.split).write(SHARED)
    data = stage_config(
        random_startup_trials=3,
        trials=8,
        strip_diagnostic_sections=strip_diagnostic_sections,
    ).model_dump(mode="json")
    data["families"] = [
        {
            "family": "linear_svm",
            "space": {
                "params": [
                    {
                        "kind": "float",
                        "name": "C",
                        "low": 0.5,
                        "high": 0.51,
                        "log": True,
                    }
                ]
            },
            "default": {"C": 0.5},
        },
        data["families"][0],
    ]
    config = root / "stage.json"
    config.write_text(
        StageTuningConfig.model_validate_json(json.dumps(data)).model_dump_json(),
        encoding="utf-8",
    )
    screening = stage_tuning.StageTuningPaths(
        corpus=corpus,
        config=config,
        out=root / "screening/trials",
        predictions=root / "screening/predictions",
        checkpoint=root / "screening/parts",
        manifest=root / "screening/manifest",
        embeddings=root / "embeddings",
        scratch=root / "scratch",
    )
    assert (
        stage_tuning.run(
            process=StageProcess(
                environ={"CODEX_THREAD_ID": "test"},
                revision=fixed_revision,
                clock=StepClock(),
            ),
            paths=screening,
        )
        is ExitCode.OK
    )
    refinement = root / "refinement.json"
    refinement.write_text(
        json.dumps({
            "random_startup_trials": 1,
            "widened": {"linear_svm.C": {"high": 100.0}},
        }),
        encoding="utf-8",
    )
    matrix = root / "matrix.json"
    matrix_data = json.loads(REPOSITORY_MATRIX.read_text(encoding="utf-8"))
    matrix_data["tuning_trials"] = 6
    matrix.write_text(json.dumps(matrix_data), encoding="utf-8")
    return stage_refinement.StageRefinementPaths(
        language=Language.EN,
        text_form=TextForm.DICTIONARY,
        corpus=corpus,
        config=config,
        stage_results=screening.out,
        stage_manifest=screening.manifest,
        refinement=refinement,
        matrix=matrix,
        out=root / "refined/trials",
        predictions=root / "refined/predictions",
        checkpoint=root / "refined/parts",
        manifest=root / "refined/manifest",
        embeddings=root / "embeddings",
        scratch=root / "scratch",
    )
