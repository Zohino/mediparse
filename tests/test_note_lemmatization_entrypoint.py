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
from mediparse.entrypoints.translation_corpus import TranslationCorpusPaths, run
from mediparse.infrastructure.morphodita_model import CZECH_TAGGER
from mediparse.infrastructure.note_table import ParquetNoteTable
from tests.support import REPOSITORY, fixed_revision, mark_synthetic
from tests.workdir_support import write_cohort, write_translation_corpus

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize(
    ("language", "model"),
    [
        (Language.EN, "en_core_web_sm"),
        (Language.CS, "czech-morfflex2.1-pdtc2.0-250909.tagger"),
    ],
)
def test_lemmatizes_and_assembles_both_languages(
    tmp_path: Path, language: Language, model: str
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
    parts = tuple(tmp_path / f"part-{i}.parquet" for i in (1, 2))
    for i, part in enumerate(parts, 1):
        assert (
            run_shard(
                environ={"CODEX_THREAD_ID": "test"},
                root=REPOSITORY,
                paths=ShardPaths(cohort=cohort, lemmas=part),
                language=language.value,
                scatteritem=f"{i}-of-2",
            )
            == ExitCode.OK
        )
    paths = AssemblyPaths(
        cohort=cohort,
        parts=parts,
        lemmas=tmp_path / "lemmas.parquet",
        manifest=tmp_path / "manifest.json",
    )
    assert (
        run_assembly(
            environ={"CODEX_THREAD_ID": "test"},
            root=REPOSITORY,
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
    assert manifest.model == model
    expected_revision = (
        hashlib.sha256((REPOSITORY / CZECH_TAGGER.path).read_bytes()).hexdigest()
        if language is Language.CS
        else "3.8.0"
    )
    assert manifest.model_revision == expected_revision
    assert manifest.environment.packages["spacy"] == "3.8.18"
    assert manifest.environment.packages["en-core-web-sm"] == "3.8.0"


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
        lemmas=tmp_path / "out.parquet",
    )
    assert (
        run_shard(
            environ={},
            root=REPOSITORY,
            paths=paths,
            language=language,
            scatteritem=scatteritem,
        )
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
        parts=(),
        lemmas=tmp_path / "out.parquet",
        manifest=tmp_path / "manifest.json",
    )
    assert (
        run_assembly(
            environ={},
            root=REPOSITORY,
            paths=paths,
            language="de",
            revision=fixed_revision,
        )
        is ExitCode.REFUSED
    )
    assert "Jazyk lemmatizace" in caplog.text
    assert not paths.manifest.exists()


@pytest.mark.parametrize("consumer", ["shard", "assembly"])
@pytest.mark.parametrize("changed", [False, True])
def test_translation_lineage_before_lemmatization(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    consumer: str,
    *,
    changed: bool,
) -> None:
    """Oba konzumenti odmítnou korpus rozšířený po ověření o jedinou zprávu."""
    workdir, source, cohort, translation = write_translation_corpus(tmp_path)
    for directory in (tmp_path, workdir, source.parent, cohort.parent):
        mark_synthetic(directory)
    assert (
        run(
            paths=TranslationCorpusPaths(
                workdir=workdir, source=source, target=cohort, out=translation
            ),
            environ={"CODEX_THREAD_ID": "test"},
            revision=fixed_revision,
        )
        is ExitCode.OK
    )
    if changed:
        write_cohort(
            cohort,
            {"90000001-DS-1": "cs\n", "90000001-DS-3": "cs\n", "90000001-DS-4": "cs\n"},
            language="cs",
        )
    lemmas = tmp_path / "lemmas.parquet"
    if consumer == "shard":
        code = run_shard(
            environ={"CODEX_THREAD_ID": "test"},
            root=REPOSITORY,
            language="cs",
            scatteritem="1-of-1",
            paths=ShardPaths(cohort=cohort, lemmas=lemmas, translation=translation),
        )
    else:
        part = tmp_path / "part.parquet"
        assert (
            run_shard(
                environ={"CODEX_THREAD_ID": "test"},
                root=REPOSITORY,
                language="cs",
                scatteritem="1-of-1",
                paths=ShardPaths(cohort=cohort, lemmas=part),
            )
            is ExitCode.OK
        )
        code = run_assembly(
            environ={"CODEX_THREAD_ID": "test"},
            root=REPOSITORY,
            language="cs",
            revision=fixed_revision,
            paths=AssemblyPaths(
                cohort=cohort,
                parts=(part,),
                lemmas=lemmas,
                manifest=tmp_path / "lemmas.json",
                translation=translation,
            ),
        )
    assert code is (ExitCode.REFUSED if changed else ExitCode.OK)
    if changed:
        assert not lemmas.exists()
        assert "corpus_sha256" in caplog.text
    else:
        assert ParquetNoteTable(lemmas).count() == 2


@pytest.mark.parametrize("consumer", ["shard", "assembly"])
@pytest.mark.parametrize("synthetic", [False, True])
def test_czech_corpus_without_manifest_requires_synthetic_origin(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    consumer: str,
    *,
    synthetic: bool,
) -> None:
    """Chybějící manifest smí oba konzumenti přijmout jen se značkou syntetiky."""
    cohort = tmp_path / "cohort.parquet"
    ParquetNoteTable(cohort).write([
        InputNote("1-DS-1", 1, Language.CS, "Syntetická zpráva.", frozenset())
    ])
    if synthetic:
        mark_synthetic(tmp_path)
    lemmas = tmp_path / "lemmas.parquet"
    if consumer == "shard":
        code = run_shard(
            environ={},
            root=REPOSITORY,
            language="cs",
            scatteritem="1-of-1",
            paths=ShardPaths(cohort=cohort, lemmas=lemmas),
        )
    else:
        code = run_assembly(
            environ={},
            root=REPOSITORY,
            language="cs",
            revision=fixed_revision,
            paths=AssemblyPaths(
                cohort=cohort,
                parts=(cohort,),
                lemmas=lemmas,
                manifest=tmp_path / "manifest.json",
            ),
        )
    assert code is (ExitCode.OK if synthetic else ExitCode.REFUSED)
    if synthetic:
        assert ParquetNoteTable(lemmas).count() == 1
    else:
        assert not lemmas.exists()
        assert (
            "Český korpus bez značky syntetiky nemá ověřenou provenanci překladu."
            in caplog.text
        )
