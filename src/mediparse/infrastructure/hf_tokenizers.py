"""Pevné revize encoderů a adaptéry tokenizace Hugging Face."""

from __future__ import annotations

from dataclasses import dataclass
from importlib.metadata import version
from typing import TYPE_CHECKING, Final, cast

from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.note_tokens import TokenizerInfo

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from transformers import PreTrainedTokenizerBase

    from mediparse.domain.stage_tuning import EncoderSpec


OVERHEAD_SENTENCE: Final = "The weather is nice today."


@dataclass(frozen=True)
class HfTokenLengths:
    """Počty tokenů dávky, s explicitní volbou ořezu a speciálních tokenů."""

    tokenizer: PreTrainedTokenizerBase
    special: bool
    strip: bool = False

    def lengths(self, texts: Sequence[str]) -> list[int]:
        """Tokenizuje beze zkracování a výplně.

        Returns:
            Počty v pořadí vstupu, pro prázdný vstup prázdný seznam.

        Raises:
            InvalidInputError: Tokenizér nepřijal vstup.
        """
        if not texts:
            return []
        prepared = [text.strip() if self.strip else text for text in texts]
        try:
            encoded = self.tokenizer(prepared, add_special_tokens=self.special)
            return [len(ids) for ids in encoded["input_ids"]]
        except (ValueError, TypeError) as error:
            msg = f"Tokenizace selhala: {type(error).__name__}."
            raise InvalidInputError(msg) from None


def counter_for(
    info: TokenizerInfo,
    tokenizer: PreTrainedTokenizerBase,
    *,
    parallel: bool,
) -> HfTokenLengths:
    """Určí režim speciálních tokenů a ořezu pro měření zpráv nebo párů.

    Returns:
        Encoder se speciálními tokeny jen mimo páry; překlad vždy po ořezu.
    """
    return HfTokenLengths(
        tokenizer,
        special=info.role == "encoder" and not parallel,
        strip=info.role == "translation",
    )


def load_tokenizer(model: str, revision: str) -> PreTrainedTokenizerBase:
    """Načte tokenizér v pevné revizi bez modelových vah.

    Returns:
        Tokenizér modelu.

    Raises:
        InvalidInputError: Tokenizér nejde načíst.
    """
    # Cache potřebuje jen metadata verzí. skops.io se musí importovat dřív než
    # transformers; jinak introspekce skops načte jeho obrazový backend a spadne
    # na PILImageResampling.
    from transformers import AutoTokenizer, logging

    # Diagnostika knihovny nesmí přidat řetězce do výstupů sešitu.
    logging.set_verbosity_error()
    try:
        return cast(
            "PreTrainedTokenizerBase",
            AutoTokenizer.from_pretrained(model, revision=revision),
        )
    except (OSError, ValueError) as error:
        msg = f"Tokenizér {model}@{revision} nelze načíst: {type(error).__name__}."
        raise InvalidInputError(msg) from None


def load_position_limit(model: str, revision: str) -> int:
    """Načte limit pozic configu v pevné revizi bez vah.

    Returns:
        Počet pozic modelu.

    Raises:
        InvalidInputError: Config modelu nelze načíst.
    """
    from transformers import AutoConfig

    try:
        return AutoConfig.from_pretrained(
            model, revision=revision
        ).max_position_embeddings
    except (OSError, ValueError) as error:
        msg = f"Config {model}@{revision} nelze načíst: {type(error).__name__}."
        raise InvalidInputError(msg) from None


def model_length(tokenizer: PreTrainedTokenizerBase, positions: int) -> int:
    """Zohlední limit tokenizéru i pozic modelu.

    Returns:
        Menší z obou limitů.
    """
    # XLM-R počítá dvě pozice paddingu navíc, mDeBERTa má v tokenizéru sentinel.
    return min(tokenizer.model_max_length, positions)


def special_tokens(tokenizer: PreTrainedTokenizerBase) -> int:
    """Změří počet speciálních tokenů na prázdném textu.

    Returns:
        Délka prázdného vstupu encoderu.
    """
    return HfTokenLengths(tokenizer, special=True).lengths([""])[0]


def prompt_overhead(ids: Sequence[int], source_length: int) -> int:
    """Odečte délku zdroje od délky promptu pevné neklinické věty.

    Returns:
        Režie promptu bez tokenů zdroje.
    """
    return len(ids) - source_length


def tokenizer_specs(
    encoders: Sequence[EncoderSpec], model: str, revision: str, window: int
) -> tuple[tuple[str, str, str, int], ...]:
    """Složí specifikace z pevných encoderů a přípravy překladu bez načítání modelů.

    Returns:
        Klíče, modely, revize a okna všech tokenizérů.
    """
    return (
        *((spec.name, spec.model, spec.revision, spec.window) for spec in encoders),
        ("translategemma", model, revision, window),
    )


def tokenizer_info(
    encoders: Sequence[EncoderSpec],
    translation: tuple[str, str, int],
    loaded: Mapping[str, PreTrainedTokenizerBase],
    positions: Mapping[str, int],
) -> list[TokenizerInfo]:
    """Spojí specifikace s počtem skutečně změřených speciálních tokenů.

    Returns:
        Konečná metadata encoderů a překladového tokenizéru.
    """
    model, revision, window = translation
    transformers_version = version("transformers")
    return [
        *(
            TokenizerInfo(
                key,
                model,
                revision,
                window,
                model_length(loaded[key], positions[key]),
                "encoder",
                special_tokens(loaded[key]),
                transformers_version,
            )
            for key, model, revision, window in tokenizer_specs(
                encoders, model, revision, window
            )[:-1]
        ),
        TokenizerInfo(
            "translategemma",
            model,
            revision,
            window,
            window,
            "translation",
            0,
            transformers_version,
        ),
    ]


def library_versions() -> tuple[tuple[str, bytes], ...]:
    """Vrátí otisky knihoven, které mohou ovlivnit délky tokenů.

    Returns:
        Pojmenované verze pro klíč cache.
    """
    return (
        ("transformers", version("transformers").encode()),
        ("tokenizers", version("tokenizers").encode()),
    )
