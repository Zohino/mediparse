"""Načtení tokenizérů Hugging Face a nastavení překladového skriptu."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from mediparse.domain.note_tokens import TranslationPrompt
from mediparse.infrastructure.hf_tokenizers import (
    OVERHEAD_SENTENCE,
    TRANSLATION_TOKENIZER,
    HfTokenLengths,
    counter_for,
    load_position_limit,
    load_tokenizer,
    prompt_overhead,
    tokenizer_info,
    tokenizer_specs,
)
from mediparse.infrastructure.note_tokens_sample import SAMPLE_LIMIT
from mediparse.infrastructure.translation_script import ScriptSplitter, load_translation

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from mediparse.domain.note_tokens import TokenizerInfo
    from mediparse.domain.representation import EncoderSpec


@dataclass(frozen=True)
class LoadedTokenization:
    """Počítadla a nastavení načtená pro jedno měření."""

    infos: tuple[TokenizerInfo, ...]
    prompt: TranslationPrompt
    counters: tuple[tuple[str, HfTokenLengths], ...]
    parallel: tuple[tuple[str, HfTokenLengths], ...]
    splitter: ScriptSplitter


@dataclass(frozen=True)
class HfTokenization:
    """Tokenizace podle pevně revidovaných modelů a skriptu překladu."""

    translation: Path
    encoders: Sequence[EncoderSpec]

    def load(self) -> LoadedTokenization:
        """Načte tokenizéry a změří režii překladového promptu.

        Returns:
            Počítadla a nastavení měření.
        """
        script = load_translation(self.translation)
        translation_model = (script.model, script.revision, script.window)
        loaded = {
            key: load_tokenizer(model, revision)
            for key, model, revision, _ in tokenizer_specs(
                self.encoders, *translation_model
            )
        }
        positions = {
            spec.name: load_position_limit(spec.model, spec.revision)
            for spec in self.encoders
        }
        infos = tokenizer_info(self.encoders, translation_model, loaded, positions)
        counters = {
            info.tokenizer: counter_for(info, loaded[info.tokenizer], parallel=False)
            for info in infos
        }
        prompt = TranslationPrompt(
            prompt_overhead(
                script.prompt_ids(loaded[TRANSLATION_TOKENIZER], OVERHEAD_SENTENCE),
                counters[TRANSLATION_TOKENIZER].lengths([OVERHEAD_SENTENCE])[0],
            ),
            script.split_ratio,
            SAMPLE_LIMIT,
        )
        return LoadedTokenization(
            tuple(infos),
            prompt,
            tuple(counters.items()),
            tuple(
                (
                    info.tokenizer,
                    counter_for(info, loaded[info.tokenizer], parallel=True),
                )
                for info in infos
            ),
            ScriptSplitter(script, loaded[TRANSLATION_TOKENIZER]),
        )
