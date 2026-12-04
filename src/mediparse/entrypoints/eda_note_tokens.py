"""Připraví cache délek tokenů, přesného dělení, částí a syntetických párů pro sešit 4."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from mediparse.application.cached_measurement import CachedMeasurement
from mediparse.application.note_tokens import NoteTokensMeasurement
from mediparse.domain.note_tokens import TOKEN_TABLES
from mediparse.entrypoints.cli import (
    RootOption,
    check_private_paths,
    command,
    configure_logging,
    invoke,
)
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.entrypoints.stage_paths import stage_config_path
from mediparse.infrastructure.eda_cache import EdaCache
from mediparse.infrastructure.eda_duckdb import EdaDatabase
from mediparse.infrastructure.file_digest import LoadedFile
from mediparse.infrastructure.hf_tokenizers import tokenizer_keys
from mediparse.infrastructure.note_texts_parquet import ParquetNoteTexts
from mediparse.infrastructure.note_tokenization import HfTokenization
from mediparse.infrastructure.note_tokens_sample import SampleNoteTexts
from mediparse.infrastructure.note_tokens_table import (
    ARTIFACT_NAMES,
    ParquetNoteTokens,
    tokens_key,
)
from mediparse.infrastructure.parallel_texts import ParallelTextFiles
from mediparse.infrastructure.repository_layout import (
    CORPUS_ROOT,
    CZECH_CORPUS,
    TRANSLATION_ROOT,
)
from mediparse.infrastructure.section_lexicon_config import (
    SECTION_LEXICON_PATH,
    load_section_lexicon,
)
from mediparse.infrastructure.stage_config import load_stage_config

if TYPE_CHECKING:
    from collections.abc import Mapping


@dataclass(frozen=True, kw_only=True)
class NoteTokensPaths:
    """Vstupní a výstupní cesty měření tokenů zpráv."""

    parquet: Path
    translation: Path
    english: Path
    czech: Path
    out: Path
    lexicon: Path
    stage: Path


def run(*, paths: NoteTokensPaths, environ: Mapping[str, str]) -> bool:
    """Stráží vstup před čtením a hashováním, pak spočítá nebo použije cache.

    Returns:
        True po výpočtu; False při platné cache.

    Raises:
        DataAccessError: Prostředí nesmí číst skutečná data.
        InvalidInputError: Vstup nebo cache neodpovídá kontraktu.
    """
    database = EdaDatabase(paths.parquet, environ)
    views = database.required_views(TOKEN_TABLES)
    encoders = load_stage_config(paths.stage).encoders
    keys = tokenizer_keys(encoders)
    return CachedMeasurement(
        EdaCache(
            paths.out / "tokens",
            ARTIFACT_NAMES,
            lambda: tokens_key(
                views,
                {
                    "translation": paths.translation,
                    "english": paths.english,
                    "czech": paths.czech,
                    "lexicon": paths.lexicon,
                },
                encoders,
            ),
            lambda path: ParquetNoteTokens(path, keys).writer(),
        ),
        NoteTokensMeasurement(
            {name: ParquetNoteTexts(views[name]) for name in TOKEN_TABLES},
            {name: SampleNoteTexts(database, name) for name in TOKEN_TABLES},
            ParallelTextFiles(paths.english, paths.czech),
            LoadedFile(paths.lexicon, load_section_lexicon),
            HfTokenization(paths.translation, encoders),
        ),
    ).run()


def main() -> ExitCode:
    """Nastaví logování a načte explicitní cesty nástroje.

    Returns:
        OK při výpočtu i platné cache, REFUSED při odmítnutém vstupu.
    """
    configure_logging()
    return invoke(_command, description=__doc__)


@command
def _command(
    *,
    parquet: Annotated[Path, typer.Option()],
    out: Annotated[Path, typer.Option()],
    root: RootOption = Path(),
) -> ExitCode:
    """Odvodí vstupy repozitáře a spustí přípravu EDA.

    Returns:
        OK při dokončení, REFUSED při neplatném vstupu.
    """
    check_private_paths(out)
    run(
        paths=NoteTokensPaths(
            parquet=parquet,
            out=out,
            translation=root / TRANSLATION_ROOT,
            english=root / CORPUS_ROOT / "en",
            czech=root / CZECH_CORPUS,
            lexicon=root / SECTION_LEXICON_PATH,
            stage=root / stage_config_path("transformers"),
        ),
        environ=os.environ,
    )
    return ExitCode.OK
