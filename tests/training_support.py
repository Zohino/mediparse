"""Syntetické souborové vstupy tréninku vítězů matice."""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING, Literal, cast

from mediparse.domain.model_input import ModelInput
from mediparse.domain.run_manifest import RefinementCandidate
from mediparse.entrypoints.model_training import TrainingPaths
from mediparse.infrastructure.note_table import ParquetNoteTable
from tests.manifest_support import refinement_manifest
from tests.model_support import (
    OVERLAPPING,
    diagnosis_notes,
    separable_notes,
    training_config,
    write_split,
)
from tests.support import REPOSITORY, repository_corpus

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from mediparse.domain.input_note import InputNote
    from mediparse.domain.tuning import ParamValue


def training_inputs(
    root: Path,
    corpus: Sequence[InputNote] | None = None,
    *,
    stage: Path | None = None,
    refinement_data: Literal["same", "foreign"] = "foreign",
    **config_fields: object,
) -> TrainingPaths:
    """Zapíše syntetický korpus a skutečné vstupy skládání tréninku.

    Returns:
        Cesty nastavení, matice, doladění a modelových artefaktů.
    """
    corpus = diagnosis_notes(corpus or separable_notes(48, OVERLAPPING))
    notes, split = root / "notes.parquet", root / "splits.parquet"
    ParquetNoteTable(notes).write(corpus)
    write_split(split, corpus)
    fields = training_config(**config_fields)
    stage = stage or REPOSITORY / "config/stage_classical.json"
    body = json.loads(stage.read_bytes())
    value = ModelInput.model_validate_json(json.dumps(fields["input"]))
    for representation in body["representations"]:
        representation["text_preprocessing"] = (
            "dictionary" if value.lemmatized else value.text_preprocessing
        )
    stage = root / "stage.json"
    stage.write_text(json.dumps(body), encoding="utf-8")
    ablation = (
        "lemmatized"
        if value.lemmatized
        else "strip"
        if value.strip_diagnostic_sections
        else None
    )
    row = {"id": fields["row_id"], "stage": "classical", "ablation": ablation}
    matrix = root / "matrix.json"
    matrix.write_text(
        json.dumps({"tuning_trials": 20, "rows": [row]}), encoding="utf-8"
    )
    settings = root / "settings.json"
    settings.write_text(
        json.dumps({
            "seed": fields["seed"],
            "validation_parts": fields["validation_parts"],
            "network_device": "cpu",
            "refinement_data": refinement_data,
        }),
        encoding="utf-8",
    )
    params = cast("dict[str, ParamValue]", fields["parameters"])
    branch = str(params.get("branch", "word/nb_svm"))
    manifest = refinement_manifest(
        stage_config_sha256=hashlib.sha256(stage.read_bytes()).hexdigest(),
        best_params={"branch": branch},
        candidates=tuple(
            RefinementCandidate(
                stage_trial=i,
                branch=branch,
                params={"branch": branch},
                stage_macro_f1=0.5,
                check_macro_f1=0.5,
            )
            for i in range(2)
        ),
        tuning_trials=20,
        completed_trials=21,
    ).model_copy(update={"best_params": params})
    refinement = root / "refinement.json"
    refinement.write_text(manifest.model_dump_json(), encoding="utf-8")
    return TrainingPaths(
        corpus=repository_corpus(notes, split),
        stage=stage,
        settings=settings,
        matrix=matrix,
        refinement=refinement,
        model=root / "out/model",
        predictions=root / "out/predictions.parquet",
        manifest=root / "out/run_manifest.json",
        costs=root / "out/training_costs.json",
    )
