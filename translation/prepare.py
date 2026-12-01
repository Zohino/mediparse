"""Sestaví požadavky na překlad zpráv a rozdělí ty, které se nevejdou.

Prompt skládá chat šablona modelu v pevné revizi, takže ID tokenů jsou přesně ta,
která model čeká, a překladový skript je na GPU jen předá. Klíč požadavku je hash
všeho, co určuje překlad, a slouží zároveň jako cache. Zpráva, které v okně zbude
na překlad méně než SPLIT_RATIO násobek tokenů maskovaného zdroje, se rozdělí na
části po sekcích, záložně po blocích a řádcích, a každá část jde jako samostatný
požadavek. Značky ___ se nahradí číslovanými [[n]] v celé zprávě před dělením.
Volba --output-beyond-window omezuje oknem jen vstup a rezervu výstupu přidá za něj.
Pokud některé zprávy rozdělit nejde, skript ohlásí jejich počet a požadavky nezapíše.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import logging
import math
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, cast

from markers import PLACEHOLDER, mask
from note_parts import UnsplittableError, part_ids, split
from transformers import AutoTokenizer, GenerationConfig

from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.note_tokens import mid_section_parts
from mediparse.domain.section_headers import SectionLexicon, section_texts
from mediparse.infrastructure.file_digest import file_sha256
from mediparse.infrastructure.section_lexicon_config import (
    SECTION_LEXICON_PATH,
    load_section_lexicon,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from transformers import PreTrainedTokenizerBase

MODEL: Final = "google/translategemma-27b-it"
REVISION: Final = "7d10f0b72f89a2d0f268cea30727d8b77c0d25c2"
WINDOW: Final = 2048
SPLIT_RATIO: Final = 2.2
OUTPUT_BEYOND_WINDOW_LEN: Final = WINDOW + math.ceil(SPLIT_RATIO * WINDOW)
DTYPE: Final = "bfloat16"
SOURCE_LANG: Final = "en"
TARGET_LANG: Final = "cs"
REQUESTS: Final = "requests.json"
LOG_FORMAT: Final = "%(asctime)s %(levelname)s %(message)s"

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Prompt:
    """Prompt jedné části zprávy a ID požadavku."""

    request_id: str
    note_id: str
    source_sha256: str
    token_ids: list[int]
    mid_section: bool


def main() -> int:
    """Zapíše požadavky na překlad, když jde rozdělit každá zpráva, která se nevejde.

    Returns:
        0 po zápisu požadavků, 1 když lexikon sekcí je neplatný, korpus nemá zprávy
        nebo se některé zprávě nevejde do okna ani jeden řádek.
    """
    logging.basicConfig(format=LOG_FORMAT)
    logger.setLevel(logging.INFO)
    args = _parser().parse_args()
    try:
        lexicon = load_section_lexicon(args.lexicon)
    except InvalidInputError as error:
        # Odmítnutí vstupu je očekávaný stav; jako refusing_invalid_input
        # hlásí příčinu bez tracebacku.
        logger.error("Neplatný lexikon sekcí: %s", error)  # ruff: ignore[error-instead-of-exception]
        return 1
    tokenizer = cast(
        "PreTrainedTokenizerBase",
        AutoTokenizer.from_pretrained(MODEL, revision=REVISION),
    )
    paths = sorted(args.source.glob("*.txt"))
    if not paths:
        logger.error("V %s nejsou žádné zprávy.", args.source)
        return 1
    max_model_len = OUTPUT_BEYOND_WINDOW_LEN if args.output_beyond_window else WINDOW
    prompts: list[Prompt] = []
    unsplittable: list[str] = []
    for path in paths:
        try:
            prompts.extend(note_prompts(tokenizer, lexicon, path, max_model_len))
        except UnsplittableError:
            unsplittable.append(path.stem)
    # Příprava běží nad MIMIC a terminál nesmí nést identifikátory zpráv.
    if unsplittable:
        logger.error("Nejde rozdělit %d zpráv.", len(unsplittable))
        return 1
    lengths = [len(prompt.token_ids) for prompt in prompts]
    logger.info(
        "Požadavků %d, prompt má medián %s a nejvýš %d tokenů z okna %d.",
        len(prompts),
        statistics.median(lengths),
        max(lengths),
        WINDOW,
    )
    divided = [prompt for prompt in prompts if prompt.request_id != prompt.note_id]
    notes = {prompt.note_id for prompt in divided}
    logger.info(
        "Rozděleno %d zpráv na %d částí z %d zpráv.",
        len(notes),
        len(divided),
        len(paths),
    )
    logger.info(
        "Přeseknutých částí sekcí %d.", sum(prompt.mid_section for prompt in prompts)
    )
    path = args.workdir / REQUESTS
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_requests(prompts, args.lexicon, max_model_len)), encoding="utf-8"
    )
    logger.info("Požadavky zapsány do %s.", path)
    return 0


def note_prompts(
    tokenizer: PreTrainedTokenizerBase,
    lexicon: SectionLexicon,
    path: Path,
    max_model_len: int = WINDOW,
) -> list[Prompt]:
    """Sestaví prompty všech částí zprávy a přiřadí jim ID a hash zdroje.

    Returns:
        Prompty maskovaných částí v pořadí zprávy.

    Raises:
        RuntimeError: Prompt zprávy nezačíná právě jedním BOS.
        UnsplittableError: Řádek zprávy se nevejde do okna ani sám.
    """
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    try:
        text = raw.decode("utf-8")
        texts = parts(tokenizer, lexicon, text, max_model_len)
        mids = mid_section_parts(mask(text), texts, lexicon)
        return [
            Prompt(request_id, path.stem, digest, prompt_ids(tokenizer, text), mid)
            for request_id, text, mid in zip(
                part_ids(path.stem, len(texts)), texts, mids, strict=True
            )
        ]
    except RuntimeError as error:
        msg = f"Prompt zprávy {path.stem} nezačíná právě jedním BOS."
        raise RuntimeError(msg) from error


def parts(
    tokenizer: PreTrainedTokenizerBase,
    lexicon: SectionLexicon,
    text: str,
    max_model_len: int = WINDOW,
) -> list[str]:
    """Zamaskuje zprávu a rozdělí ji podle okna a rezervy na překlad.

    Returns:
        Maskované části zprávy v původním pořadí.

    Raises:
        UnsplittableError: Řádek zprávy se nevejde do okna ani sám.
    """
    return split(
        section_texts(mask(text), lexicon),
        functools.partial(fits, tokenizer, max_model_len=max_model_len),
    )


def note_fits(tokenizer: PreTrainedTokenizerBase, text: str) -> bool:
    """Ověří okno překladu po maskování celé zprávy.

    EDA ji volá přes TranslationScript.fits, aby měla stejnou kontrolu masky.

    Returns:
        Zda se maskovaná zpráva vejde včetně rezervy na překlad.
    """
    return fits(tokenizer, mask(text))


def fits(
    tokenizer: PreTrainedTokenizerBase, text: str, max_model_len: int = WINDOW
) -> bool:
    """Ověří, že se prompt vejde do okna a v celkové délce zbývá rezerva na překlad.

    Returns:
        Zda prompt nepřesáhne okno a v `max_model_len` zbývá rezerva.
    """
    prompt, source = budget(tokenizer, text)
    return prompt <= WINDOW and max_model_len - prompt >= SPLIT_RATIO * source


def budget(tokenizer: PreTrainedTokenizerBase, text: str) -> tuple[int, int]:
    """Spočítá tokeny připraveného promptu a zdroje.

    EDA ji volá přes TranslationScript.budget.

    Returns:
        Počet tokenů promptu a ořezaného zdroje bez speciálních tokenů.
    """
    return (
        len(prompt_ids(tokenizer, text)),
        len(tokenizer(text.strip(), add_special_tokens=False)["input_ids"]),
    )


def prompt_ids(tokenizer: PreTrainedTokenizerBase, text: str) -> list[int]:
    """Sestaví tokeny promptu chat šablonou modelu v pevné revizi.

    Returns:
        Tokeny promptu včetně právě jednoho BOS.

    Raises:
        RuntimeError: Prompt nezačíná právě jedním BOS.
    """
    content = {
        "type": "text",
        "source_lang_code": SOURCE_LANG,
        "target_lang_code": TARGET_LANG,
        "text": text,
    }
    # Anotace transformers nezahrnují multimodální content ani nezúží návrat
    # při return_dict=True; chat šablona translategemma oba tvary vyžaduje.
    token_ids: list[int] = cast("Any", tokenizer).apply_chat_template(
        [{"role": "user", "content": [content]}],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
    )["input_ids"]
    if token_ids[0] != tokenizer.bos_token_id or token_ids[1] == tokenizer.bos_token_id:
        msg = "Prompt nezačíná právě jedním BOS."
        raise RuntimeError(msg)
    return token_ids


def _requests(
    prompts: Sequence[Prompt], lexicon_path: Path, max_model_len: int
) -> dict[str, object]:
    stop = GenerationConfig.from_pretrained(MODEL, revision=REVISION).eos_token_id
    header = {
        "model": MODEL,
        "revision": REVISION,
        "dtype": DTYPE,
        "window": WINDOW,
        "max_model_len": max_model_len,
        "masking": PLACEHOLDER,
        "decoding": {"temperature": 0.0, "stop_token_ids": stop},
    }
    requests = [
        {
            "id": prompt.request_id,
            "note_id": prompt.note_id,
            "key": _key(header, prompt.token_ids),
            "source_sha256": prompt.source_sha256,
            "prompt_token_ids": prompt.token_ids,
        }
        for prompt in prompts
    ]
    return {
        **header,
        "splitting": {
            "lexicon_sha256": file_sha256(lexicon_path),
            "split_ratio": SPLIT_RATIO,
            "mid_section_parts": sum(prompt.mid_section for prompt in prompts),
        },
        "requests": requests,
    }


def _key(header: Mapping[str, object], token_ids: Sequence[int]) -> str:
    canonical = json.dumps(
        {**header, "prompt_token_ids": token_ids},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("resources/synthetic/en"),
        help="adresář anglických zpráv",
    )
    parser.add_argument(
        "--workdir",
        type=Path,
        default=Path("build/translation"),
        help=f"adresář, kam se zapíše {REQUESTS}",
    )
    parser.add_argument(
        "--lexicon", type=Path, default=SECTION_LEXICON_PATH, help="JSON lexikon sekcí"
    )
    parser.add_argument(
        "--output-beyond-window",
        action="store_true",
        help=f"okno omezuje jen prompt, výstup smí do {OUTPUT_BEYOND_WINDOW_LEN} tokenů",
    )
    return parser


if __name__ == "__main__":
    raise SystemExit(main())
