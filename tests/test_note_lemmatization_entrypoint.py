"""Skutečné taggery nad syntetickými kohortami obou jazyků."""

from __future__ import annotations

import hashlib
import shutil
from typing import TYPE_CHECKING

import pytest

from mediparse.domain.input_note import InputNote
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.language import Language
from mediparse.domain.lemmatization import LemmatizationManifest, Shard
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.entrypoints.note_lemmatization import (
    AssemblyPaths,
    ShardPaths,
    run_assembly,
    run_shard,
    shard_of,
)
from mediparse.infrastructure.morphodita_model import MORPHODITA_MODELS
from mediparse.infrastructure.note_table import ParquetNoteTable
from tests.support import REPOSITORY, fixed_revision, mark_synthetic

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize(
    ("language", "lowercase", "tag_negation"),
    [(Language.EN, True, False), (Language.CS, False, True)],
)
def test_lemmatizes_and_assembles_both_languages(
    tmp_path: Path, language: Language, *, lowercase: bool, tag_negation: bool
) -> None:
    """Dva díly skutečného modelu vytvoří úplný korpus a platný manifest."""
    mark_synthetic(tmp_path)
    cohort = tmp_path / "cohort.parquet"
    if language is Language.CS:
        shutil.copyfile(REPOSITORY / "resources/synthetic/cs.parquet", cohort)
    else:
        ParquetNoteTable(cohort).write([
            InputNote("1-DS-1", 1, Language.EN, "Denies fevers.", frozenset())
        ])
    tagger = REPOSITORY / MORPHODITA_MODELS[language].path
    parts = tuple(tmp_path / f"part-{i}.parquet" for i in (1, 2))
    for i, part in enumerate(parts, 1):
        assert (
            run_shard(
                environ={"CODEX_THREAD_ID": "test"},
                paths=ShardPaths(cohort=cohort, tagger=tagger, lemmas=part),
                language=language.value,
                scatteritem=f"{i}-of-2",
            )
            == ExitCode.OK
        )
    paths = AssemblyPaths(
        cohort=cohort,
        tagger=tagger,
        parts=parts,
        lemmas=tmp_path / "lemmas.parquet",
        manifest=tmp_path / "manifest.json",
    )
    assert (
        run_assembly(
            environ={"CODEX_THREAD_ID": "test"},
            paths=paths,
            language=language.value,
            revision=fixed_revision,
        )
        == ExitCode.OK
    )
    assert ParquetNoteTable(paths.lemmas).count() == ParquetNoteTable(cohort).count()
    manifest = LemmatizationManifest.model_validate_json(paths.manifest.read_bytes())
    assert manifest.source_sha256 == hashlib.sha256(cohort.read_bytes()).hexdigest()
    assert (
        manifest.corpus_sha256 == hashlib.sha256(paths.lemmas.read_bytes()).hexdigest()
    )
    assert manifest.tagger_sha256 == hashlib.sha256(tagger.read_bytes()).hexdigest()
    assert manifest.lowercase is lowercase
    assert manifest.tag_negation is tag_negation
    assert manifest.tagger == (
        "czech-morfflex2.1-pdtc2.0-250909.tagger"
        if language is Language.CS
        else "english-morphium-wsj-140407-no_negation.tagger"
    )


def test_shard_of_parses_scatteritem() -> None:
    """Tvar Snakemake určuje index i počet dílů."""
    assert shard_of("2-of-5") == Shard(index=2, count=5)
    with pytest.raises(InvalidInputError):
        shard_of("2of5")


@pytest.mark.parametrize(
    ("language", "scatteritem", "message"),
    [("en", "2of5", "Díl musí mít platný tvar"), ("de", "1-of-1", "Jazyk lemmatizace")],
)
def test_shard_refuses_invalid_arguments(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    language: str,
    scatteritem: str,
    message: str,
) -> None:
    """Neplatné argumenty dílu jsou odmítnutí bez otevření dat."""
    paths = ShardPaths(
        cohort=tmp_path / "missing.parquet",
        tagger=tmp_path / "model.tagger",
        lemmas=tmp_path / "out.parquet",
    )
    assert (
        run_shard(environ={}, paths=paths, language=language, scatteritem=scatteritem)
        is ExitCode.REFUSED
    )
    assert message in caplog.text
    assert not paths.lemmas.exists()


def test_assembly_refuses_invalid_language(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Nepodporovaný jazyk složení je doménové odmítnutí."""
    paths = AssemblyPaths(
        cohort=tmp_path / "missing.parquet",
        tagger=tmp_path / "model.tagger",
        parts=(),
        lemmas=tmp_path / "out.parquet",
        manifest=tmp_path / "manifest.json",
    )
    assert (
        run_assembly(environ={}, paths=paths, language="de", revision=fixed_revision)
        is ExitCode.REFUSED
    )
    assert "Jazyk lemmatizace" in caplog.text
    assert not paths.manifest.exists()
