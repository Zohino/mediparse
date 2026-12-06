"""Lemmatizace s převodem velikosti písmen a záporem podle připnutého modelu."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Self

from ufal.morphodita import Forms, TaggedLemmas, Tagger, TokenRanges

from mediparse.domain.inputs import InvalidInputError

if TYPE_CHECKING:
    from pathlib import Path

    from mediparse.infrastructure.morphodita_model import MorphoditaModel


@dataclass(frozen=True)
class MorphoditaLemmatizer:
    """Načtený tagger používaný opakovaně bez sdílení stavu tokenizéru."""

    tagger: Tagger
    lowercase: bool
    tag_negation: bool

    @classmethod
    def load(cls, model: MorphoditaModel, path: Path) -> Self:
        """Načte binární model z lokálního souboru.

        Returns:
            Lemmatizátor s načteným taggerem.

        Raises:
            InvalidInputError: Model nelze načíst.
        """
        tagger = Tagger.load(str(path))
        if tagger is None:
            msg = f"Model MorphoDiTa {path} nelze načíst; nainstalujte jej příkazem pixi run --frozen mediparse-morphodita-model."
            raise InvalidInputError(msg)
        return cls(tagger, model.lowercase, model.tag_negation)

    def lemmatize(self, text: str) -> str:
        """Nahradí tokeny surovými lemmaty se zachovaným záporem.

        Returns:
            Text se základními tvary a původními oddělovači.

        Raises:
            InvalidInputError: Text obsahuje znak NUL.
        """
        if "\x00" in text:
            msg = "Text pro lemmatizaci nesmí obsahovat znak NUL."
            raise InvalidInputError(msg)
        # Anglický tagger nelemmatizuje slova s velkým písmenem; TF-IDF stejně používá malá.
        if self.lowercase:
            text = text.lower()
        tokenizer = self.tagger.newTokenizer()
        tokenizer.setText(text)
        forms, lemmas, ranges = Forms(), TaggedLemmas(), TokenRanges()
        morpho = self.tagger.getMorpho()
        parts: list[str] = []
        end = 0
        while tokenizer.nextSentence(forms, ranges):
            self.tagger.tag(forms, lemmas)
            for lemma, span in zip(lemmas, ranges, strict=True):
                # Rozsahy zachovají ___, čísla a hranice pro analyzátor char_wb.
                parts.append(text[end : span.start])
                # PDT nese zápor na 11. pozici značky (N), základní tvar je kladný.
                prefix = "ne" if self.tag_negation and lemma.tag[10] == "N" else ""
                parts.append(prefix + morpho.rawLemma(lemma.lemma))
                end = span.start + span.length
        parts.append(text[end:])
        return "".join(parts)
