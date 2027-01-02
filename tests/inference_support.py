"""Sdílená příprava syntetického uloženého modelu a ověřené inference."""

from __future__ import annotations

import shutil
from dataclasses import replace
from typing import TYPE_CHECKING, Final, NamedTuple

from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.input_note import InputNote
from mediparse.domain.language import Language
from mediparse.domain.matrix import Ablation
from mediparse.domain.model_input import TextPreprocessing
from mediparse.entrypoints import model_inference, model_training
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.infrastructure.note_table import ParquetNoteTable
from mediparse.infrastructure.spacy_lemmatizer import SpacyLemmatizer
from mediparse.infrastructure.windows_energy import WindowsPackageEnergy
from tests.model_support import (
    SEPARABLE_VOCABULARY,
    SPELLING_VOCABULARY,
    prediction,
    sectioned_notes,
    separable_notes,
    with_negative_controls,
)
from tests.support import (
    REPOSITORY_DIAGNOSIS_CANDIDATES,
    REPOSITORY_MEASUREMENT_PROTOCOL,
    REPOSITORY_SECTION_HEADERS,
    fixed_revision,
)
from tests.training_support import training_inputs

if TYPE_CHECKING:
    from pathlib import Path

    from mediparse.domain.representation import Device


NOTES = (
    InputNote("1-DS-1", 1, Language.EN, "text a", frozenset()),
    InputNote("2-DS-1", 2, Language.EN, "text b", frozenset()),
    InputNote("3-DS-1", 3, Language.EN, "text c", frozenset()),
)
HELD_OUT = (
    prediction("3-DS-1", score=1.5, diagnosis=Diagnosis.CKD),
    prediction("1-DS-1", score=-0.5, diagnosis=Diagnosis.CKD),
)

PATIENTS: Final = 48


class Trained(NamedTuple):
    """Cesty k výstupům tréninku."""

    notes: Path
    lemmas: Path
    manifest: Path
    model: Path
    predictions: Path


def train_model(  # ruff: ignore[too-many-arguments]
    root: Path,
    *,
    strip: bool = False,
    lemmatized: bool = False,
    sections: bool = False,
    normalize: bool = False,
    vocabulary: tuple[str, str] | None = None,
) -> Trained:
    """Natrénuje syntetickou klasiku s volitelným předzpracováním.

    Returns:
        Cesty tréninkových vstupů a artefaktů.
    """
    corpus = (
        sectioned_notes(PATIENTS)
        if sections
        else separable_notes(
            PATIENTS,
            vocabulary or (SPELLING_VOCABULARY if normalize else SEPARABLE_VOCABULARY),
        )
    )
    if sections or normalize:
        corpus = with_negative_controls(corpus)
    ablation = Ablation.STRIP if strip else None
    if lemmatized:
        ablation = Ablation.LEMMATIZED
    paths = training_inputs(
        root,
        corpus,
        tuned=TextPreprocessing.NORMALIZED if normalize else TextPreprocessing.NONE,
        ablation=ablation,
    )
    corpus = ParquetNoteTable(paths.corpus.cohort).read()
    if lemmatized:
        lemmatizer = SpacyLemmatizer.load()
        ParquetNoteTable(paths.corpus.lemmas).write(
            replace(note, text=lemmatizer.lemmatize(note.text)) for note in corpus
        )
    candidates = root / "candidates.json"
    shutil.copy(REPOSITORY_DIAGNOSIS_CANDIDATES, candidates)
    paths = replace(paths, corpus=replace(paths.corpus, candidates=candidates))
    trained = Trained(
        paths.corpus.cohort,
        paths.corpus.lemmas,
        paths.manifest,
        paths.model,
        paths.predictions,
    )
    code = model_training.run(
        paths=paths,
        row_id="row",
        fold=0,
        environ={},
        revision=fixed_revision,
        cuda_visible_devices="",
        cuda_device_order=None,
    )
    assert code is ExitCode.OK
    return trained


def infer_model(
    trained: Trained,
    tmp_path: Path,
    *,
    cuda_visible_devices: str | None = "",
    threads: int = 2,
    device: Device = "cpu",
    **changes: Path,
) -> ExitCode:
    """Spustí ověřenou inferenci nad artefakty syntetického tréninku.

    Returns:
        Návratový kód kroku inference.
    """
    inference = changes.get("inference", tmp_path / "inference.parquet")
    paths = model_inference.InferencePaths(
        lemmas=trained.lemmas,
        cohort=trained.notes,
        training_manifest=trained.manifest,
        protocol=REPOSITORY_MEASUREMENT_PROTOCOL,
        manifest=inference.with_suffix(".manifest.json"),
        lexicon=REPOSITORY_SECTION_HEADERS,
        model=trained.model,
        predictions=trained.predictions,
        inference=inference,
        costs=inference.with_suffix(".costs.json"),
    )
    return model_inference.run(
        environ={},
        threads=threads,
        package_energy=WindowsPackageEnergy(powershell=tmp_path / "missing"),
        device=device,
        paths=replace(paths, **changes),
        revision=fixed_revision,
        cuda_visible_devices=cuda_visible_devices,
        cuda_device_order=None,
    )
