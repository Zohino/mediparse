"""Syntetické souborové vstupy tréninku vítězů matice."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from typing import TYPE_CHECKING, Literal

from mediparse.domain.language import Language
from mediparse.domain.model_input import TextForm, TextPreprocessing
from mediparse.domain.run_manifest import RefinementCandidate
from mediparse.entrypoints.model_training import TrainingPaths
from mediparse.infrastructure.diagnosis_candidates_file import CandidatesNormalizations
from mediparse.infrastructure.note_table import ParquetNoteTable
from tests.corpus_support import write_lemma_manifest
from tests.manifest_support import refinement_manifest
from tests.model_support import (
    BEST_PARAMS,
    OVERLAPPING,
    diagnosis_notes,
    separable_notes,
    write_split,
)
from tests.support import REPOSITORY, mark_synthetic, repository_corpus

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from mediparse.domain.input_note import InputNote
    from mediparse.domain.matrix import Ablation
    from mediparse.domain.tuning import ParamValue


# Parametry oddělují osy syntetických vstupů a provozní nastavení testovaného běhu.
def training_inputs(  # ruff: ignore[too-many-arguments]
    root: Path,
    corpus: Sequence[InputNote] | None = None,
    *,
    stage: Path | None = None,
    params: dict[str, ParamValue] | None = None,
    ablation: Ablation | None = None,
    tuned: TextPreprocessing = TextPreprocessing.NONE,
    seed: int = 0,
    validation_parts: int = 3,
    refinement_data: Literal["same", "foreign"] = "foreign",
    stage_name: str = "classical",
    language: Language = Language.EN,
    text_form: TextForm | None = None,
) -> TrainingPaths:
    """Zapíše syntetický korpus a skutečné vstupy skládání tréninku.

    Returns:
        Cesty nastavení, matice, doladění a modelových artefaktů.
    """
    corpus = diagnosis_notes(corpus or separable_notes(48, OVERLAPPING))
    corpus = tuple(replace(note, language=language) for note in corpus)
    notes, split = root / "notes.parquet", root / "splits.parquet"
    ParquetNoteTable(notes).write(corpus)
    shared = write_split(split, corpus)
    stage = stage or REPOSITORY / f"config/stage_{stage_name}.json"
    body = json.loads(stage.read_bytes())
    for representation in body["representations"]:
        representation["text_preprocessing"] = tuned
    stage = root / "stage.json"
    stage.write_text(json.dumps(body), encoding="utf-8")
    text_form = text_form or (
        TextForm.LEMMAS
        if language is Language.CS
        else TextForm.DICTIONARY
        if tuned.normalizes
        else TextForm.ORIGINAL
    )
    row = {
        "text_form": text_form,
        "language": language,
        "id": "row",
        "stage": stage_name,
        "ablation": ablation,
    }
    matrix = root / "matrix.json"
    matrix.write_text(
        json.dumps({"tuning_trials": 20, "rows": [row]}), encoding="utf-8"
    )
    settings = root / "settings.json"
    settings.write_text(
        json.dumps({
            "seed": seed,
            "validation_parts": validation_parts,
            "network_device": "cpu",
            "refinement_data": refinement_data,
        }),
        encoding="utf-8",
    )
    params = BEST_PARAMS if params is None else params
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
    )
    paths = repository_corpus(notes, split)
    if language is Language.CS:
        mark_synthetic(root)
        paths = replace(paths, lemmatization=root / "lemmatization.json")
        ParquetNoteTable(paths.lemmas).write(corpus)
        write_lemma_manifest(root / "lemmatization.json", notes, paths.lemmas, language)
    # Neplatné best_params musí odmítnout až loader tréninku, ne příprava testu.
    manifest = manifest.model_copy(
        update={
            "best_params": params,
            "language": language,
            "text_preprocessing": {
                rep["name"]: text_form.preprocessing(tuned)
                for rep in body["representations"]
            },
            "text_normalization": {
                rep["name"]: CandidatesNormalizations(paths.candidates).load(
                    text_form.preprocessing(tuned)
                )
                for rep in body["representations"]
            },
            "dataset_sha256": hashlib.sha256(notes.read_bytes()).hexdigest(),
            "split_sha256": shared.split.sha256(),
            "lemmas_sha256": hashlib.sha256(paths.lemmas.read_bytes()).hexdigest()
            if text_form.lemmatized
            else None,
        }
    )
    refinement = root / "refinement.json"
    refinement.write_text(manifest.model_dump_json(), encoding="utf-8")
    return TrainingPaths(
        corpus=paths,
        stage=stage,
        settings=settings,
        matrix=matrix,
        refinement=refinement,
        model=root / "out/model",
        predictions=root / "out/predictions.parquet",
        manifest=root / "out/run_manifest.json",
        costs=root / "out/training_costs.json",
    )
