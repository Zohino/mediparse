"""Nástroj pro přípravu cache měření zpráv před renderem EDA."""

from __future__ import annotations

import os
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from mediparse.application.cached_measurement import CachedMeasurement
from mediparse.application.note_features import NoteFeaturesMeasurement
from mediparse.entrypoints.cli import (
    RootOption,
    check_private_paths,
    command,
    configure_logging,
    invoke,
)
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.infrastructure.diagnosis_candidates_file import (
    CANDIDATES_PATH,
    load_diagnosis_variants,
    load_text_normalization,
)
from mediparse.infrastructure.eda_cache import EdaCache
from mediparse.infrastructure.eda_duckdb import EdaDatabase
from mediparse.infrastructure.file_digest import LoadedFile
from mediparse.infrastructure.note_features_table import (
    ARTIFACTS,
    ParquetNoteFeatures,
    note_features_key,
)
from mediparse.infrastructure.note_texts_parquet import ParquetNoteTexts
from mediparse.infrastructure.section_lexicon_config import (
    SECTION_LEXICON_PATH,
    load_section_lexicon,
)
from mediparse.infrastructure.sklearn_classifier import tfidf_vectorizer

if TYPE_CHECKING:
    from collections.abc import Mapping


def run(
    parquet: Path,
    lexicon: Path,
    candidates: Path,
    out: Path,
    environ: Mapping[str, str],
) -> bool:
    """Složí strážený výpočet, nebo použije cache se stejným klíčem.

    Returns:
        True, pokud se měření počítalo; False při platné cache.

    Raises:
        InvalidInputError: Vstup nebo cache neodpovídá kontraktu.
        DataAccessError: Prostředí nesmí číst skutečná data.
    """
    discharge = EdaDatabase(parquet, environ).required_views(["discharge"])["discharge"]
    return CachedMeasurement(
        EdaCache(
            out,
            tuple(name for name, _ in ARTIFACTS),
            lambda: note_features_key(discharge, lexicon, candidates),
            lambda path: ParquetNoteFeatures(path).writer(),
        ),
        NoteFeaturesMeasurement(
            ParquetNoteTexts(discharge),
            LoadedFile(lexicon, load_section_lexicon),
            LoadedFile(candidates, partial(load_text_normalization, variants=True)),
            LoadedFile(candidates, load_diagnosis_variants),
            lambda normalization: tfidf_vectorizer(normalization).build_analyzer(),
        ),
    ).run()


def main() -> ExitCode:
    """Načte explicitní cesty nástroje a nastaví logování.

    Returns:
        OK při výpočtu i platné cache; REFUSED při odmítnutí vstupu.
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
    run(parquet, root / SECTION_LEXICON_PATH, root / CANDIDATES_PATH, out, os.environ)
    return ExitCode.OK
