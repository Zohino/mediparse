"""Připraví cache délek tokenů, přesného dělení, částí a syntetických párů pro sešit 4."""

from __future__ import annotations

import argparse
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from mediparse.application.note_tokens import MeasureNoteTokens
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.note_tokens import TOKEN_TABLES, TranslationPrompt
from mediparse.entrypoints.cli import configure_logging, refusing_invalid_input
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.infrastructure.eda_cache import is_current, pending_cache
from mediparse.infrastructure.eda_duckdb import EdaDatabase
from mediparse.infrastructure.hf_tokenizers import (
    OVERHEAD_SENTENCE,
    counter_for,
    load_tokenizer,
    prompt_overhead,
    tokenizer_info,
    tokenizer_specs,
)
from mediparse.infrastructure.note_texts_parquet import ParquetNoteTexts
from mediparse.infrastructure.note_tokens_sample import SAMPLE_LIMIT, SampleNoteTexts
from mediparse.infrastructure.note_tokens_table import (
    ARTIFACTS,
    ParquetNoteTokens,
    tokens_key,
)
from mediparse.infrastructure.parallel_texts import read_parallel
from mediparse.infrastructure.section_lexicon_config import load_section_lexicon
from mediparse.infrastructure.translation_script import ScriptSplitter, load_translation

if TYPE_CHECKING:
    from collections.abc import Mapping

logger = logging.getLogger(__name__)


@dataclass(frozen=True, kw_only=True)
class NoteTokensPaths:
    """Vstupní a výstupní cesty měření tokenů zpráv."""

    parquet: Path
    translation: Path
    english: Path
    czech: Path
    out: Path
    lexicon: Path


def run(*, paths: NoteTokensPaths, environ: Mapping[str, str]) -> bool:
    """Stráží vstup před čtením a hashováním, pak spočítá nebo použije cache.

    Returns:
        True po výpočtu; False při platné cache.

    Raises:
        DataAccessError: Prostředí nesmí číst skutečná data.
        InvalidInputError: Vstup nebo cache neodpovídá kontraktu.
    """
    database = EdaDatabase(paths.parquet, environ)
    views = database.guarded_views()
    for table in TOKEN_TABLES:
        if table not in views:
            msg = f"V adresáři tabulek chybí {table}.parquet."
            raise InvalidInputError(msg)
    script = load_translation(paths.translation)
    translation_model = (script.model, script.revision, script.window)
    key = tokens_key(
        views,
        {
            "translation": paths.translation,
            "english": paths.english,
            "czech": paths.czech,
            "lexicon": paths.lexicon,
        },
        translation_model,
    )
    directory = paths.out / "tokens"
    artifacts = tuple(name for name, _ in ARTIFACTS)
    if is_current(directory, key, artifacts):
        logger.info("cache tokenů platí")
        return False
    pairs = read_parallel(paths.english, paths.czech)
    lexicon = load_section_lexicon(paths.lexicon)
    loaded = {
        key: load_tokenizer(model, revision)
        for key, model, revision, _ in tokenizer_specs(*translation_model)
    }
    infos = tokenizer_info(*translation_model, loaded)
    counters = {
        info.tokenizer: counter_for(info, loaded[info.tokenizer], parallel=False)
        for info in infos
    }
    prompt = TranslationPrompt(
        prompt_overhead(
            script.prompt_ids(loaded["translategemma"], OVERHEAD_SENTENCE),
            counters["translategemma"].lengths([OVERHEAD_SENTENCE])[0],
        ),
        script.split_ratio,
        SAMPLE_LIMIT,
    )
    with (
        pending_cache(directory, key, artifacts) as temporary,
        ParquetNoteTokens(temporary).writer() as sink,
    ):
        sink.settings(infos, prompt)
        total = MeasureNoteTokens(
            {name: ParquetNoteTexts(views[name]) for name in TOKEN_TABLES},
            {name: SampleNoteTexts(database, name) for name in TOKEN_TABLES},
            counters["xlmr"],
            counters["mdeberta"],
            counters["translategemma"],
            tuple(
                (
                    info.tokenizer,
                    counter_for(info, loaded[info.tokenizer], parallel=True),
                )
                for info in infos
            ),
            ScriptSplitter(script, loaded["translategemma"]),
            sink,
            lexicon,
        ).run(pairs)
    logger.info("Délky tokenů zapsány: %d zpráv.", total)
    return True


def main() -> ExitCode:
    """Nastaví logování a načte explicitní cesty nástroje.

    Returns:
        OK při výpočtu i platné cache, REFUSED při odmítnutém vstupu.
    """
    configure_logging()
    return _run_cli()


@refusing_invalid_input
def _run_cli() -> ExitCode:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("parquet", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name, default in {
        "translation": "translation",
        "english": "resources/synthetic/en",
        "czech": "resources/synthetic/cs",
        "lexicon": "config/section_headers.json",
    }.items():
        parser.add_argument(f"--{name}", type=Path, default=Path(default))
    args = parser.parse_args()
    run(
        paths=NoteTokensPaths(
            parquet=args.parquet,
            translation=args.translation,
            english=args.english,
            czech=args.czech,
            out=args.out,
            lexicon=args.lexicon,
        ),
        environ=os.environ,
    )
    return ExitCode.OK
