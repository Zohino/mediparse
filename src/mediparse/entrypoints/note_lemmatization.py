"""Vstupní body lemmatizace dílu a složení kohorty."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

from mediparse.application.note_lemmatization import LemmaAssembly, ShardLemmatization
from mediparse.application.translated_corpus_lineage import TranslatedCorpusLineage
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.language import Language
from mediparse.domain.lemmatization import Shard
from mediparse.entrypoints.cli import configure_logging, refusing_invalid_input
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.infrastructure.data_access_guard import check_inputs_access
from mediparse.infrastructure.file_digest import FileArtifact, LoadedFile
from mediparse.infrastructure.json_file import JsonModelFile
from mediparse.infrastructure.morphodita_lemmatizer import MorphoditaLemmatizer
from mediparse.infrastructure.morphodita_model import CZECH_TAGGER
from mediparse.infrastructure.note_table import ParquetNoteTable
from mediparse.infrastructure.package_versions import (
    InstalledEnvironment,
    installed_versions,
)
from mediparse.infrastructure.source_revision import revision_source
from mediparse.infrastructure.spacy_lemmatizer import (
    MODEL_NAME,
    MODEL_PACKAGE,
    SpacyLemmatizer,
)
from mediparse.infrastructure.synthetic_marker import MarkerFile
from mediparse.infrastructure.translation_corpus_manifest import (
    load_translation_corpus_manifest,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from mediparse.domain.environment import SourceRevision

PACKAGES: Final = (
    "python",
    "ufal.morphodita",
    "spacy",
    MODEL_PACKAGE,
    "pyarrow",
    "pydantic",
    "snakemake",
)


@dataclass(frozen=True, kw_only=True)
class ShardPaths:
    """Cesty kohorty a výstupu jednoho dílu."""

    cohort: Path
    lemmas: Path
    translation: Path | None = None


@dataclass(frozen=True, kw_only=True)
class AssemblyPaths:
    """Vstupy a výstupy složení lemmatizované kohorty."""

    cohort: Path
    parts: tuple[Path, ...]
    lemmas: Path
    manifest: Path
    translation: Path | None = None


def _check_cohort(
    environ: Mapping[str, str],
    cohort: Path,
    translation: Path | None,
    language: Language,
) -> None:
    check_inputs_access(
        environ, (cohort,) if translation is None else (cohort, translation)
    )
    if language is Language.CS:
        TranslatedCorpusLineage(
            manifest=LoadedFile(translation, load_translation_corpus_manifest)
            if translation is not None
            else None,
            corpus=FileArtifact(cohort),
            origin=MarkerFile(cohort.parent),
        ).run()


def shard_of(scatteritem: str) -> Shard:
    """Převede označení Snakemake na platný díl.

    Returns:
        Index a počet dílů.

    Raises:
        InvalidInputError: Označení není platné k-of-N.
    """
    match = re.fullmatch(r"(\d+)-of-(\d+)", scatteritem)
    if match is not None:
        try:
            return Shard(index=int(match[1]), count=int(match[2]))
        except ValueError:
            pass
    msg = "Díl musí mít platný tvar k-of-N."
    raise InvalidInputError(msg)


def _language_of(value: str) -> Language:
    try:
        return Language(value)
    except ValueError:
        msg = "Jazyk lemmatizace musí být en nebo cs."
        raise InvalidInputError(msg) from None


def main_shard(
    *, paths: ShardPaths, language: str, scatteritem: str, log: Path
) -> ExitCode:
    """Nastaví log dílu a spustí lemmatizaci.

    Returns:
        Návratový kód kroku.
    """
    configure_logging(log)
    return run_shard(
        environ=os.environ,
        root=Path.cwd(),
        paths=paths,
        language=language,
        scatteritem=scatteritem,
    )


@refusing_invalid_input
def run_shard(
    *,
    environ: Mapping[str, str],
    root: Path,
    paths: ShardPaths,
    language: str,
    scatteritem: str,
) -> ExitCode:
    """Ověří přístup ke kohortě a zlemmatizuje její díl.

    Returns:
        OK po zápisu, REFUSED při neplatném nebo nepovoleném vstupu.
    """
    selected = _language_of(language)
    shard = shard_of(scatteritem)
    _check_cohort(environ, paths.cohort, paths.translation, selected)
    ShardLemmatization(
        language=selected,
        shard=shard,
        source=ParquetNoteTable(paths.cohort),
        lemmatizer=MorphoditaLemmatizer.load(root / CZECH_TAGGER.path)
        if selected is Language.CS
        else SpacyLemmatizer.load(),
        sink=ParquetNoteTable(paths.lemmas),
    ).run()
    return ExitCode.OK


def main_assembly(*, paths: AssemblyPaths, language: str, log: Path) -> ExitCode:
    """Nastaví log složení a poskytovatele revize zdrojů.

    Returns:
        Návratový kód kroku.
    """
    configure_logging(log)
    return run_assembly(
        environ=os.environ,
        root=Path.cwd(),
        paths=paths,
        language=language,
        revision=revision_source(os.environ, Path.cwd()),
    )


@refusing_invalid_input
def run_assembly(
    *,
    environ: Mapping[str, str],
    root: Path,
    paths: AssemblyPaths,
    language: str,
    revision: Callable[[], SourceRevision],
) -> ExitCode:
    """Ověří přístup ke všem datům a složí kohortu s manifestem.

    Returns:
        OK po zápisu, REFUSED při neplatném nebo nepovoleném vstupu.
    """
    selected = _language_of(language)
    check_inputs_access(environ, paths.parts)
    _check_cohort(environ, paths.cohort, paths.translation, selected)
    LemmaAssembly(
        language=selected,
        cohort=ParquetNoteTable(paths.cohort),
        parts=tuple(ParquetNoteTable(part) for part in paths.parts),
        sink=ParquetNoteTable(paths.lemmas),
        source_file=FileArtifact(paths.cohort),
        corpus_file=FileArtifact(paths.lemmas),
        model=CZECH_TAGGER.path.name if selected is Language.CS else MODEL_NAME,
        model_revision=FileArtifact(root / CZECH_TAGGER.path).sha256()
        if selected is Language.CS
        else installed_versions((MODEL_PACKAGE,))[MODEL_PACKAGE],
        environment=InstalledEnvironment(PACKAGES, revision),
        manifest=JsonModelFile(paths.manifest),
    ).run()
    return ExitCode.OK
