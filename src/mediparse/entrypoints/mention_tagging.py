"""Vstupní body označení dílu a složení nálezů modelů."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

from mediparse.application.mention_tagging import MentionAssembly, ShardTagging
from mediparse.domain.inputs import InvalidInputError
from mediparse.entrypoints.cli import configure_logging, refusing_invalid_input
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.entrypoints.scatter import shard_of
from mediparse.infrastructure.data_access_guard import check_inputs_access
from mediparse.infrastructure.file_digest import FileArtifact
from mediparse.infrastructure.json_file import JsonModelFile
from mediparse.infrastructure.ner_config import load_ner_config
from mediparse.infrastructure.ner_tagger import prepare_tagger
from mediparse.infrastructure.note_mentions_table import ParquetNoteMentions
from mediparse.infrastructure.note_table import ParquetNoteTable
from mediparse.infrastructure.package_versions import InstalledEnvironment
from mediparse.infrastructure.source_revision import revision_source

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from mediparse.domain.environment import SourceRevision
    from mediparse.domain.model_mentions import NerConfig, NerModel

PACKAGES: Final = (
    "python",
    "torch",
    "transformers",
    "tokenizers",
    "stanza",
    "pyarrow",
    "pydantic",
    "snakemake",
)


@dataclass(frozen=True, kw_only=True)
class ShardPaths:
    """Vstupy a výstup označení jednoho dílu."""

    cohort: Path
    config: Path
    mentions: Path


@dataclass(frozen=True, kw_only=True)
class AssemblyPaths:
    """Díly, kohorta a výstupy složení."""

    cohort: Path
    config: Path
    parts: tuple[Path, ...]
    mentions: Path
    manifest: Path


def _model(config: NerConfig, model: str) -> NerModel:
    try:
        return config.models[model]
    except KeyError:
        msg = "Neznámý model označování zmínek."
        raise InvalidInputError(msg) from None


def main_shard(
    *, paths: ShardPaths, model: str, scatteritem: str, log: Path
) -> ExitCode:
    """Nastaví log a spustí označení dílu.

    Returns:
        Návratový kód kroku.
    """
    configure_logging(log)
    return run_shard(
        paths=paths, model=model, scatteritem=scatteritem, environ=os.environ
    )


@refusing_invalid_input
def run_shard(
    *, paths: ShardPaths, model: str, scatteritem: str, environ: Mapping[str, str]
) -> ExitCode:
    """Ověří přístup před načtením vah i kohorty.

    Returns:
        OK po zápisu, jinak REFUSED.
    """
    check_inputs_access(environ, (paths.cohort,))
    config = load_ner_config(paths.config)
    selected = _model(config, model)
    # Dva procesy sdílejí 6 GB karty; Stanza proto používá dávku 32 vět.
    sentence_batch = 32 if selected.library == "stanza" else 128
    ShardTagging(
        shard=shard_of(scatteritem),
        source=ParquetNoteTable(paths.cohort),
        tagger=prepare_tagger(
            config,
            selected,
            device="cuda",
            sentence_batch=sentence_batch,
            single_note_sentence_batch=sentence_batch,
        )(),
        sink=ParquetNoteMentions(paths.mentions),
    ).run()
    return ExitCode.OK


def main_assembly(*, paths: AssemblyPaths, model: str, log: Path) -> ExitCode:
    """Nastaví log a revizi zdrojů složení.

    Returns:
        Návratový kód kroku.
    """
    configure_logging(log)
    return run_assembly(
        paths=paths,
        model=model,
        environ=os.environ,
        revision=revision_source(os.environ, Path.cwd()),
    )


@refusing_invalid_input
def run_assembly(
    *,
    paths: AssemblyPaths,
    model: str,
    environ: Mapping[str, str],
    revision: Callable[[], SourceRevision],
) -> ExitCode:
    """Ověří přístup ke všem soukromým vstupům a složí nálezy.

    Returns:
        OK po zápisu, jinak REFUSED.
    """
    check_inputs_access(environ, (paths.cohort, *paths.parts))
    config = load_ner_config(paths.config)
    MentionAssembly(
        cohort=ParquetNoteTable(paths.cohort),
        parts=tuple(ParquetNoteMentions(path) for path in paths.parts),
        sink=ParquetNoteMentions(paths.mentions),
        cohort_file=FileArtifact(paths.cohort),
        mentions_file=FileArtifact(paths.mentions),
        config_file=FileArtifact(paths.config),
        model=_model(config, model),
        sentences=config.sentences,
        environment=InstalledEnvironment(PACKAGES, revision),
        manifest=JsonModelFile(paths.manifest),
    ).run()
    return ExitCode.OK
