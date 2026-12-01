"""Měření celých tabulek, přesného dělení vzorku a paralelní syntetiky."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from mediparse.domain.note_tokens import (
    NoteSplit,
    NoteTokens,
    ParallelTokens,
    SplitSample,
    TranslationPart,
    mid_section_parts,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from mediparse.application.ports.corpus import NoteTexts
    from mediparse.application.ports.provenance import LoadedInput
    from mediparse.domain.note_tokens import TokenizerInfo, TranslationPrompt
    from mediparse.domain.section_headers import SectionLexicon


class TokenLengths(Protocol):
    """Počítadlo délek dávky textů v pořadí vstupu."""

    def lengths(self, texts: Sequence[str]) -> list[int]:
        """Vrátí jednu délku na vstupní text."""
        ...


class TranslationSplitter(Protocol):
    """Přesné rozhodnutí o okně, části překladu a jejich rozpočet."""

    def fits(self, text: str) -> bool:
        """Určí, zda se zpráva vejde bez dělení."""
        ...

    def split(self, text: str, lexicon: SectionLexicon) -> NoteSplit | None:
        """Vrátí maskovaný text a části, nebo None pro nedělitelnou zprávu."""
        ...

    def budget(self, part: str) -> tuple[int, int]:
        """Vrátí tokeny promptu a zdroje připravené části."""
        ...


class NoteTokenSink(Protocol):
    """Zápis faktů o tokenech, vzorku a syntetických párech."""

    def settings(
        self, infos: Sequence[TokenizerInfo], prompt: TranslationPrompt
    ) -> None:
        """Zapíše nastavení tokenizérů a promptu."""

    def notes(self, table: str, rows: Sequence[NoteTokens]) -> None:
        """Zapíše dávku délek zpráv dané tabulky."""
        ...

    def sample(self, rows: Sequence[SplitSample]) -> None:
        """Zapíše fakta o přesném dělení vzorku."""
        ...

    def parts(self, rows: Sequence[TranslationPart]) -> None:
        """Zapíše rozpočet a přeseknutí sekcí jednotlivých částí."""
        ...

    def parallel(self, rows: Sequence[ParallelTokens]) -> None:
        """Zapíše délky veřejných paralelních textů."""
        ...


@dataclass(frozen=True)
class MeasureNoteTokens:
    """Změří tokeny přes porty bez znalosti souborů a modelových knihoven."""

    texts: Mapping[str, NoteTexts]
    samples: Mapping[str, NoteTexts]
    xlmr: TokenLengths
    mdeberta: TokenLengths
    translategemma: TokenLengths
    parallel_tokenizers: Sequence[tuple[str, TokenLengths]]
    splitter: TranslationSplitter
    sink: NoteTokenSink
    lexicon: SectionLexicon

    def run(self, pairs: Sequence[tuple[str, str, str]]) -> int:
        """Zapíše délky zpráv a párů, dělení vzorku, rozpočet a přeseknutí částí.

        Returns:
            Počet zpráv celých tabulek.
        """
        total = sum(self._notes(table, source) for table, source in self.texts.items())
        for table, source in self.samples.items():
            self._sample(table, source)
        for key, counter in self.parallel_tokenizers:
            english = counter.lengths([en for _, en, _ in pairs])
            czech = counter.lengths([cs for _, _, cs in pairs])
            self.sink.parallel([
                ParallelTokens(pair[0], key, en, cs)
                for pair, en, cs in zip(pairs, english, czech, strict=True)
            ])
        return total

    def _notes(self, table: str, source: NoteTexts) -> int:
        total = 0
        for batch in source.batches():
            texts = [text for _, text in batch]
            self.sink.notes(
                table,
                [
                    NoteTokens(note[0], xlmr, mdeberta, gemma)
                    for note, xlmr, mdeberta, gemma in zip(
                        batch,
                        self.xlmr.lengths(texts),
                        self.mdeberta.lengths(texts),
                        self.translategemma.lengths(texts),
                        strict=True,
                    )
                ],
            )
            total += len(batch)
        return total

    def _sample(self, table: str, source: NoteTexts) -> None:
        for batch in source.batches():
            rows = []
            part_rows = []
            for note_id, text in batch:
                split = self.splitter.split(text, self.lexicon)
                rows.append(
                    SplitSample(
                        table,
                        note_id,
                        self.splitter.fits(text),
                        0 if split is None else len(split.parts),
                        split is None,
                    )
                )
                if split is not None:
                    part_rows.extend(self._parts(table, note_id, split))
            self.sink.sample(rows)
            self.sink.parts(part_rows)

    def _parts(
        self, table: str, note_id: str, split: NoteSplit
    ) -> list[TranslationPart]:
        mid = mid_section_parts(split.masked, split.parts, self.lexicon)
        return [
            TranslationPart(table, note_id, index, *self.splitter.budget(part), inside)
            for index, (part, inside) in enumerate(
                zip(split.parts, mid, strict=True), start=1
            )
        ]


class Tokenization(Protocol):
    """Načtená počítadla a nastavení tokenizace."""

    @property
    def infos(self) -> Sequence[TokenizerInfo]:
        """Vrátí metadata použitých tokenizérů."""

    @property
    def prompt(self) -> TranslationPrompt:
        """Vrátí režii a rozpočet překladového promptu."""

    @property
    def xlmr(self) -> TokenLengths:
        """Vrátí počítadlo tokenů XLM-R."""

    @property
    def mdeberta(self) -> TokenLengths:
        """Vrátí počítadlo tokenů mDeBERTa."""

    @property
    def translategemma(self) -> TokenLengths:
        """Vrátí počítadlo tokenů TranslateGemma."""

    @property
    def parallel(self) -> Sequence[tuple[str, TokenLengths]]:
        """Vrátí pojmenovaná počítadla paralelních textů."""

    @property
    def splitter(self) -> TranslationSplitter:
        """Vrátí přesné dělení podle překladového skriptu."""


class TokenizationSource(Protocol):
    """Zdroj tokenizérů a režie promptu."""

    def load(self) -> Tokenization:
        """Načte nastavení a počítadla."""


class ParallelPairs(Protocol):
    """Zdroj paralelních veřejných textů."""

    def read(self) -> Sequence[tuple[str, str, str]]:
        """Načte identifikátor a oba texty párů."""


@dataclass(frozen=True)
class NoteTokensMeasurement:
    """Načte vstupy měření až po rozhodnutí cache."""

    texts: Mapping[str, NoteTexts]
    samples: Mapping[str, NoteTexts]
    pairs: ParallelPairs
    lexicon: LoadedInput[SectionLexicon]
    tokenization: TokenizationSource

    def measure(self, sink: NoteTokenSink) -> int:
        """Načte nastavení a zapíše měření tokenů.

        Returns:
            Počet zpráv celých tabulek.
        """
        pairs = self.pairs.read()
        lexicon = self.lexicon.read().value
        tokenization = self.tokenization.load()
        sink.settings(tokenization.infos, tokenization.prompt)
        return MeasureNoteTokens(
            self.texts,
            self.samples,
            tokenization.xlmr,
            tokenization.mdeberta,
            tokenization.translategemma,
            tokenization.parallel,
            tokenization.splitter,
            sink,
            lexicon,
        ).run(pairs)
