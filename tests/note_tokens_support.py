"""Lokální tokenizér a zkonstruované vstupy pro kontrakt tokenových artefaktů."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import batched
from typing import TYPE_CHECKING, Final

from hypothesis import strategies as st

from mediparse.domain.note_tokens import NoteSplit
from tests.section_support import REPOSITORY_LEXICON
from tests.support import REPOSITORY

if TYPE_CHECKING:
    from pathlib import Path

    from transformers import PreTrainedTokenizerFast

    from mediparse.domain.section_headers import SectionLexicon

UNKNOWN = "<unk>"
BOS = "<bos>"
EOS = "<eos>"

SECTION_NOTE = "Chief Complaint:\na b c ___\nHistory of Present Illness:\nx ___"
MASKED_SECTION_NOTE = (
    "Chief Complaint:\na b c [[1]]\nHistory of Present Illness:\nx [[2]]"
)
SECTION_PARTS = (
    "Chief Complaint:\na b c [[1]]",
    "History of Present Illness:\nx [[2]]",
)

NOTES = (("n1", "a b c"), ("n2", ""), ("n3", "  a b \n"), ("n4", "a\n\nb\n\nc"))


def copy_prepare(directory: Path, *, window: int, split_ratio: float) -> Path:
    """Zkopíruje přípravu s testovacím oknem a ověří změnu obou deklarací.

    Returns:
        Cesta upraveného prepare.py ve složce se sourozeneckými skripty.
    """
    source = (REPOSITORY / "translation/prepare.py").read_bytes()
    replacements = {
        b"WINDOW: Final = 2048": f"WINDOW: Final = {window}".encode(),
        b"SPLIT_RATIO: Final = 2.2": f"SPLIT_RATIO: Final = {split_ratio}".encode(),
    }
    for original, replacement in replacements.items():
        assert source.count(original) == 1, original
        source = source.replace(original, replacement)
        assert replacement in source
    path = directory / "prepare.py"
    path.write_bytes(source)
    return path


def word_tokenizer() -> PreTrainedTokenizerFast:
    """Vytvoří tokenizér se dvěma speciálními tokeny bez souborů a sítě.

    Returns:
        WordLevel s chat režií BOS, x a y, tedy tři tokeny.
    """
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from tokenizers.processors import TemplateProcessing
    from transformers import PreTrainedTokenizerFast

    backend = Tokenizer(
        WordLevel(
            {
                "<unk>": 0,
                "<bos>": 1,
                "<eos>": 2,
                "a": 3,
                "b": 4,
                "c": 5,
                "x": 6,
                "y": 7,
            },
            unk_token=UNKNOWN,
        )
    )
    backend.pre_tokenizer = WhitespaceSplit()
    backend.post_processor = TemplateProcessing(
        single="<bos> $A <eos>", special_tokens=[("<bos>", 1), ("<eos>", 2)]
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token=BOS,
        eos_token=EOS,
        unk_token=UNKNOWN,
        chat_template="{{ bos_token }}x {{ messages[0]['content'][0]['text'] }} y",
    )


@dataclass(frozen=True)
class FakeSplitter:
    """Ruční orákulum: bloky po prázdných řádcích, nejvýš dvě slova na část."""

    capacity: int = 2

    def fits(self, text: str) -> bool:
        """Vrátí pravdu nejvýš pro dvě slova.

        Returns:
            Zda se vejde celý text.
        """
        return len(text.split()) <= self.capacity

    def split(self, text: str, lexicon: SectionLexicon) -> NoteSplit:
        """Rozdělí zprávu po blocích a přerostlé bloky po slovech.

        Returns:
            Text a části do kapacity slov.
        """
        del lexicon
        blocks = tuple(block.strip() for block in text.split("\n\n") if block.strip())
        parts = []
        for block in blocks:
            if self.fits(block):
                parts.append(block)
            else:
                parts.extend(
                    " ".join(words)
                    for words in batched(block.split(), self.capacity, strict=False)
                )
        return NoteSplit(text, tuple(parts))

    @staticmethod
    def budget(part: str) -> tuple[int, int]:
        """Spočítá slova s režií tří tokenů chatu.

        Returns:
            Počet slov plus tři a počet slov.
        """
        return len(part.split()) + 3, len(part.split())


def marker_tokenizer() -> PreTrainedTokenizerFast:
    """Rozliší růst značky z jednoho tokenu ___ na tři tokeny [[n]].

    Returns:
        WordLevel s chat režií tří tokenů a dělením slov a interpunkce.
    """
    from tokenizers.pre_tokenizers import Whitespace

    tokenizer = word_tokenizer()
    tokenizer.backend_tokenizer.pre_tokenizer = Whitespace()
    return tokenizer


def whitespace_tokenizer() -> PreTrainedTokenizerFast:
    """Rozliší nový řádek jako token od mezer oddělujících slova.

    Returns:
        WordLevel, kde dvě slova a nový řádek mají bez ořezu tři tokeny.
    """
    from tokenizers.pre_tokenizers import Split

    tokenizer = word_tokenizer()
    tokenizer.backend_tokenizer.pre_tokenizer = Split(" ", behavior="removed")
    return tokenizer


_HEADERS: Final = tuple(
    f"{name}:"
    for section in REPOSITORY_LEXICON.sections.values()
    for name in section.synonyms
)


@st.composite
def notes(draw: st.DrawFn) -> str:
    """Sestaví řádky a hlavičky s různým počtem prázdných řádků.

    Returns:
        Neprázdný text vhodný pro skutečné dělení.
    """
    lines = draw(
        st.lists(
            st.one_of(
                st.from_regex(r"[a-z ]{1,20}", fullmatch=True),
                st.sampled_from(_HEADERS),
                st.sampled_from(REPOSITORY_LEXICON.preamble).map(
                    lambda name: f"{name}: ___"
                ),
            ),
            min_size=1,
            max_size=20,
        )
    )
    indents = draw(
        st.lists(st.sampled_from(("", "  ")), min_size=len(lines), max_size=len(lines))
    )
    separator = draw(st.sampled_from(("\n", "\n\n", "\n\n\n")))
    return separator.join(
        indent + line for indent, line in zip(indents, lines, strict=True)
    )
