"""Délky tokenů zpráv, nastavení tokenizérů a fakta o dělení překladu."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import accumulate
from typing import TYPE_CHECKING, Final, Literal

from mediparse.domain.section_headers import SectionLexicon, split_sections

if TYPE_CHECKING:
    from collections.abc import Sequence

TOKEN_TABLES: Final = ("discharge", "radiology")


@dataclass(frozen=True)
class NoteTokens:
    """Délky jedné zprávy ve třech tokenizérech."""

    note_id: str
    xlmr: int
    mdeberta: int
    translategemma: int


@dataclass(frozen=True)
class TokenizerInfo:
    """Pevná revize tokenizéru a parametry okna."""

    tokenizer: str
    model: str
    revision: str
    window: int
    role: Literal["encoder", "translation"]
    special_tokens: int
    transformers: str


@dataclass(frozen=True)
class TranslationPrompt:
    """Změřená režie chat šablony a rezerva na překlad."""

    prompt_overhead: int
    split_ratio: float
    sample_limit: int


@dataclass(frozen=True)
class SplitSample:
    """Přesné dělení jedné zprávy deterministického vzorku."""

    note_table: str
    note_id: str
    fits: bool
    parts: int
    unsplittable: bool


@dataclass(frozen=True)
class ParallelTokens:
    """Délky jednoho veřejného syntetického páru bez speciálních tokenů."""

    pair_id: str
    tokenizer: str
    english: int
    czech: int


@dataclass(frozen=True)
class NoteSplit:
    """Maskovaná zpráva a její části v původním pořadí."""

    masked: str
    parts: tuple[str, ...]


@dataclass(frozen=True)
class TranslationPart:
    """Rozpočet části a začátek uvnitř sekce maskované zprávy."""

    note_table: str
    note_id: str
    part: int
    prompt_tokens: int
    source_tokens: int
    mid_section: bool


def part_starts(text: str, parts: Sequence[str]) -> tuple[int, ...]:
    """Najde začátky částí postupným hledáním neprázdných řádků.

    Returns:
        Offset prvního neprázdného znaku části, u bílé části aktuální kurzor.

    Raises:
        ValueError: Řádek části není v textu za předchozím řádkem.
    """
    # Části ořezávají bloky a řádky a mění počet prázdných řádků mezi bloky,
    # proto celá část nemusí být podřetězcem původní zprávy.
    starts = []
    cursor = 0
    for part in parts:
        positions = []
        for line in filter(None, map(str.strip, part.split("\n"))):
            position = text.find(line, cursor)
            if position == -1:
                msg = "Část není úsekem zprávy."
                raise ValueError(msg)
            positions.append(position)
            cursor = position + len(line)
        starts.append(positions[0] if positions else cursor)
    return tuple(starts)


def mid_section_parts(
    text: str, parts: Sequence[str], lexicon: SectionLexicon
) -> tuple[bool, ...]:
    """Určí, zda před částí leží v téže sekci neprázdný text.

    Returns:
        Příznaky začátků uvnitř sekce v pořadí částí.
    """
    if not text.strip():
        return (False,) * len(parts)
    chunks = [
        section.header + section.body for section in split_sections(text, lexicon)
    ]
    offsets = accumulate(map(len, chunks), initial=0)
    content_starts = {
        offset + len(chunk) - len(chunk.lstrip())
        for offset, chunk in zip(offsets, chunks, strict=False)
    }
    return tuple(start not in content_starts for start in part_starts(text, parts))
