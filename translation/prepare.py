"""Sestaví požadavky na překlad zpráv a rozdělí ty, které se nevejdou.

Prompt skládá chat šablona modelu v pevné revizi, takže ID tokenů jsou přesně ta,
která model čeká, a překladový skript je na GPU jen předá. Klíč požadavku je hash
všeho, co určuje překlad, a slouží zároveň jako cache. Zpráva, které v okně zbude
na překlad méně než SPLIT_RATIO násobek tokenů maskovaného zdroje, se rozdělí na
části po sekcích, záložně po blocích, řádcích, slovech a znacích, a každá část jde
jako samostatný požadavek. Značky ___ se nahradí číslovanými [[n]] v celé zprávě
před dělením. Zdroj čte z parquetu.
Volba --output-beyond-window omezuje oknem jen vstup a rezervu výstupu přidá za něj.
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
from itertools import chain
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, cast

from corpus import SourceNote, source_texts
from markers import PLACEHOLDER, mask, restored_blanks
from note_parts import content_chars, part_ids, split
from records import LOG_FORMAT, REQUESTS, SOURCE_LANG, TARGET_LANG, atomic_path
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
    from collections.abc import Iterable, Mapping, Sequence
    from typing import TextIO

    from transformers import PreTrainedTokenizerBase

MODEL: Final = "google/translategemma-27b-it"
REVISION: Final = "7d10f0b72f89a2d0f268cea30727d8b77c0d25c2"
WINDOW: Final = 2048
SPLIT_RATIO: Final = 2.2
OUTPUT_BEYOND_WINDOW_LEN: Final = WINDOW + math.ceil(SPLIT_RATIO * WINDOW)
DTYPE: Final = "bfloat16"
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Prompt:
    """Prompt jedné části zprávy a ID požadavku."""

    request_id: str
    note_id: str
    source_sha256: str
    token_ids: list[int]
    mid_section: bool
    markers: int
    content_chars: int


def main() -> int:
    """Zapíše požadavky na překlad zpráv korpusu.

    Returns:
        0 po zápisu požadavků, 1 když je lexikon sekcí neplatný nebo korpus nemá zprávy.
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
    notes = source_texts(args.source)
    try:
        first = next(notes, None)
    except InvalidInputError as error:
        logger.error("%s", error)  # ruff: ignore[error-instead-of-exception]
        return 1
    if first is None:
        logger.error("V %s nejsou žádné zprávy.", args.source)
        return 1
    max_model_len = OUTPUT_BEYOND_WINDOW_LEN if args.output_beyond_window else WINDOW
    header = _key_header(max_model_len)
    path = args.workdir / REQUESTS
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with (
            atomic_path(path) as temporary,
            temporary.open("w", encoding="utf-8") as stream,
        ):
            stream.write(
                json.dumps(
                    {
                        **header,
                        "splitting": {
                            "lexicon_sha256": file_sha256(args.lexicon),
                            "split_ratio": SPLIT_RATIO,
                        },
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            lengths, divided_notes, divided_parts, mid_parts, count = _write_plan(
                stream, chain([first], notes), tokenizer, lexicon, header, max_model_len
            )
    except InvalidInputError as error:
        logger.error("%s", error)  # ruff: ignore[error-instead-of-exception]
        return 1
    logger.info(
        "Požadavků %d, prompt má medián %s a nejvýš %d tokenů z okna %d.",
        len(lengths),
        statistics.median(lengths),
        max(lengths),
        WINDOW,
    )
    logger.info(
        "Rozděleno %d zpráv na %d částí z %d zpráv.",
        divided_notes,
        divided_parts,
        count,
    )
    logger.info("Přeseknutých částí sekcí %d.", mid_parts)
    logger.info("Požadavky zapsány do %s.", path)
    return 0


def _write_plan(  # ruff: ignore[too-many-arguments, too-many-positional-arguments]
    stream: TextIO,
    notes: Iterable[SourceNote],
    tokenizer: PreTrainedTokenizerBase,
    lexicon: SectionLexicon,
    header: Mapping[str, object],
    max_model_len: int,
) -> tuple[list[int], int, int, int, int]:
    lengths: list[int] = []
    divided_notes = divided_parts = mid_parts = count = 0
    for count, note in enumerate(notes, 1):
        prompts = note_prompts(tokenizer, lexicon, note, max_model_len)
        divided = len(prompts) > 1
        divided_notes += divided
        divided_parts += len(prompts) if divided else 0
        for prompt in prompts:
            lengths.append(len(prompt.token_ids))
            mid_parts += prompt.mid_section
            stream.write(
                json.dumps(_request_line(header, prompt), ensure_ascii=False) + "\n"
            )
        if count % 10_000 == 0:
            logger.info("Připraveno %d zpráv.", count)
    return lengths, divided_notes, divided_parts, mid_parts, count


def note_prompts(
    tokenizer: PreTrainedTokenizerBase,
    lexicon: SectionLexicon,
    note: SourceNote,
    max_model_len: int = WINDOW,
) -> list[Prompt]:
    """Sestaví prompty všech částí zprávy a přiřadí jim ID a hash zdroje.

    Returns:
        Prompty maskovaných částí v pořadí zprávy.

    Raises:
        RuntimeError: Prompt zprávy nezačíná právě jedním BOS.
    """
    try:
        text = note.text
        texts = parts(tokenizer, lexicon, text, max_model_len)
        mids = mid_section_parts(mask(text), texts, lexicon)
        return [
            Prompt(
                request_id,
                note.note_id,
                note.sha256,
                prompt_ids(tokenizer, text),
                mid,
                restored_blanks(text),
                content_chars(text),
            )
            for request_id, text, mid in zip(
                part_ids(note.note_id, len(texts)), texts, mids, strict=True
            )
        ]
    except RuntimeError as error:
        msg = f"Prompt zprávy {note.note_id} nezačíná právě jedním BOS."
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
        ValueError: Do okna se nevejde ani jeden znak.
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


def _key_header(max_model_len: int) -> dict[str, object]:
    stop = GenerationConfig.from_pretrained(MODEL, revision=REVISION).eos_token_id
    return {
        "model": MODEL,
        "revision": REVISION,
        "dtype": DTYPE,
        "window": WINDOW,
        "max_model_len": max_model_len,
        "masking": PLACEHOLDER,
        "decoding": {"temperature": 0.0, "stop_token_ids": stop},
    }


def _request_line(header: Mapping[str, object], prompt: Prompt) -> dict[str, object]:
    return {
        "id": prompt.request_id,
        "note_id": prompt.note_id,
        "key": _key(header, prompt.token_ids),
        "source_sha256": prompt.source_sha256,
        "markers": prompt.markers,
        "content_chars": prompt.content_chars,
        "mid_section": prompt.mid_section,
        "prompt_token_ids": prompt.token_ids,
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
        required=True,
        help="parquet se sloupci note_id a text, seřazený podle note_id",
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
