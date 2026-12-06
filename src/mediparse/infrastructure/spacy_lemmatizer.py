"""Anglická kontextová lemmatizace se zachováním oddělovačů textu."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Self

import spacy

from mediparse.domain.inputs import InvalidInputError

if TYPE_CHECKING:
    from spacy.language import Language


MODEL_NAME: Final = "en_core_web_sm"
MODEL_PACKAGE: Final = "en-core-web-sm"


@dataclass(frozen=True)
class SpacyLemmatizer:
    """Načtený anglický model používaný opakovaně v jednom procesu."""

    nlp: Language

    @classmethod
    def load(cls) -> Self:
        """Načte připnutý model bez parseru a rozpoznávání entit.

        Returns:
            Lemmatizátor s anglickým modelem.

        Raises:
            InvalidInputError: Model není nainstalovaný.
        """
        try:
            return cls(spacy.load(MODEL_NAME, exclude=["parser", "ner"]))
        except OSError:
            msg = f"Model spaCy {MODEL_NAME} není dostupný v prostředí projektu."
            raise InvalidInputError(msg) from None

    def lemmatize(self, text: str) -> str:
        """Nahradí nemezerové tokeny lemmaty a zachová jejich původní okolí.

        Returns:
            Text se základními tvary a původními oddělovači.
        """
        # Nadpisy tagger bere jako vlastní jména a nelemmatizuje je; TF-IDF stejně používá malá písmena.
        text = text.lower()
        parts: list[str] = []
        end = 0
        for token in self.nlp(text):
            if token.is_space:
                continue
            # PROPN si drží velká písmena nekonzistentně; TF-IDF stejně používá malá.
            parts.extend((text[end : token.idx], token.lemma_.lower()))
            end = token.idx + len(token)
        parts.append(text[end:])
        return "".join(parts)
