"""Argumenty a otisk sdíleného modelového korpusu nezávisle na nástroji."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from mediparse.domain.input_note import InputNote
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.language import Language
from mediparse.entrypoints import model_corpus
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.entrypoints.model_corpus_paths import ModelCorpusPaths
from mediparse.entrypoints.translation_corpus import run as translation_run
from mediparse.infrastructure.note_table import ParquetNoteTable
from tests.corpus_support import write_lemma_manifest
from tests.support import fixed_revision, mark_synthetic
from tests.workdir_support import write_translation_corpus


def test_corpus_paths_by_convention() -> None:
    """Kořen dat mění kohortu a split, konfigurace zůstávají v repu."""
    assert ModelCorpusPaths.by_convention(data=Path("D")) == ModelCorpusPaths(
        lemmas=Path("D") / "lemmas-en.parquet",
        cohort=Path("D/cohort.parquet"),
        split=Path("D/splits.parquet"),
        candidates=Path("config/diagnosis_candidates.json"),
        lexicon=Path("config/section_headers.json"),
    )


@pytest.mark.parametrize(
    "changed",
    ["config", "split", "candidates", "lexicon", "dataset_sha256", "packages"],
)
def test_checkpoint_key_changes_with_each_input(tmp_path: Path, changed: str) -> None:
    """Každý vědecký vstup a verze knihoven jsou součástí klíče."""
    inputs = {
        name: tmp_path / name for name in ("config", "split", "candidates", "lexicon")
    }
    for path in inputs.values():
        path.write_bytes(b"synthetic")
    corpus = ModelCorpusPaths(
        lemmas=tmp_path / "lemmas-en.parquet",
        cohort=tmp_path / "cohort",
        split=inputs["split"],
        candidates=inputs["candidates"],
        lexicon=inputs["lexicon"],
    )
    packages = {"python": "test"}
    config = inputs["config"]
    before = model_corpus.checkpoint_key(config, corpus, "dataset", packages)
    assert model_corpus.checkpoint_key(config, corpus, "dataset", packages) == before
    dataset = "dataset"
    if changed == "dataset_sha256":
        dataset = "other"
    elif changed == "packages":
        packages = {"python": "other"}
    else:
        path = inputs[changed]
        path.write_bytes(path.read_bytes() + b" ")
    assert model_corpus.checkpoint_key(config, corpus, dataset, packages) != before


def test_czech_corpus_requires_translation_provenance(tmp_path: Path) -> None:
    """Čeština vyžaduje buď značku syntetiky, nebo shodný manifest překladu."""
    paths = write_translation_corpus(tmp_path)
    corpus = replace(ModelCorpusPaths.by_convention(data=tmp_path), cohort=paths.target)
    with pytest.raises(InvalidInputError, match="nemá ověřenou provenanci"):
        model_corpus.model_corpus(
            corpus,
            language=Language.CS,
            lemmatized=False,
            strip_diagnostic_sections=False,
        )
    mark_synthetic(paths.target.parent)
    model_corpus.model_corpus(
        corpus, language=Language.CS, lemmatized=False, strip_diagnostic_sections=False
    )
    assert (
        translation_run(environ={}, paths=paths, revision=fixed_revision) is ExitCode.OK
    )
    corpus = replace(corpus, translation=paths.out)
    corpus.cohort.write_bytes(corpus.cohort.read_bytes() + b" ")
    with pytest.raises(InvalidInputError, match="corpus_sha256"):
        model_corpus.model_corpus(
            corpus,
            language=Language.CS,
            lemmatized=False,
            strip_diagnostic_sections=False,
        )


@pytest.mark.parametrize(
    "changed", ["source_sha256", "corpus_sha256", "language", "missing"]
)
def test_czech_lemmas_must_come_from_cohort(tmp_path: Path, changed: str) -> None:
    """Ani syntetika nepustí lemmata jiného překladu, jazyka či obsahu."""
    mark_synthetic(tmp_path)
    manifest = tmp_path / "lemmatization.json"
    corpus = replace(
        ModelCorpusPaths.by_convention(data=tmp_path), lemmatization=manifest
    )
    note = InputNote("1-DS-1", 1, Language.CS, "syntetická zpráva", frozenset())
    ParquetNoteTable(corpus.cohort).write([note])
    ParquetNoteTable(corpus.lemmas).write([note])
    source = corpus.cohort
    if changed == "source_sha256":
        source = tmp_path / "other.parquet"
        ParquetNoteTable(source).write([
            note,
            replace(note, note_id="2-DS-1", subject_id=2),
        ])
    write_lemma_manifest(
        manifest,
        source,
        corpus.lemmas,
        Language.EN if changed == "language" else Language.CS,
    )
    model_corpus.model_corpus(
        replace(corpus, lemmatization=None)
        if changed == "missing"
        else replace(corpus, cohort=source),
        language=Language.CS,
        lemmatized=False,
        strip_diagnostic_sections=False,
    )
    if changed == "corpus_sha256":
        corpus.lemmas.write_bytes(corpus.lemmas.read_bytes() + b" ")
    if changed == "missing":
        corpus = replace(corpus, lemmatization=None)
    with pytest.raises(
        InvalidInputError, match="manifest" if changed == "missing" else changed
    ):
        model_corpus.model_corpus(
            corpus,
            language=Language.CS,
            lemmatized=True,
            strip_diagnostic_sections=False,
        )
