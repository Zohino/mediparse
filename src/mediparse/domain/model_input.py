"""Volby vstupu modelu: ablace diagnostických sekcí a úroveň předzpracování textu."""

from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, model_validator

from mediparse.domain.language import Language


class TextPreprocessing(StrEnum):
    """Žebříček předzpracování od původního textu po přepis slovníkem variant."""

    NONE = "none"
    NORMALIZED = "normalized"
    DICTIONARY = "dictionary"

    @property
    def normalizes(self) -> bool:
        """Zda úroveň normalizuje klinický text a rozvíjí zkratky diagnóz."""
        return self is not TextPreprocessing.NONE

    @property
    def rewrites_variants(self) -> bool:
        """Zda úroveň navíc přepisuje varianty a překlepy ze slovníku."""
        return self is TextPreprocessing.DICTIONARY


class ModelInput(BaseModel):
    """Sdílené volby vstupu pro řádek matice a config tréninku."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    strip_diagnostic_sections: bool
    text_preprocessing: TextPreprocessing
    lemmatized: bool

    @classmethod
    def main(cls, language: Language, tuned: TextPreprocessing) -> Self:
        """Odvodí hlavní vstup: česká lemmata bez slovníku, anglický vítěz.

        Returns:
            Vstup společný doladění a tréninku daného jazyka.
        """
        return cls(
            strip_diagnostic_sections=False,
            text_preprocessing=tuned
            if language is Language.EN
            else TextPreprocessing.NONE,
            lemmatized=language is Language.CS,
        )

    @model_validator(mode="after")
    def _lemmatization_requires_plain_text(self) -> Self:
        if self.lemmatized and (
            self.text_preprocessing is not TextPreprocessing.NONE
            or self.strip_diagnostic_sections
        ):
            msg = "Lemmatizovaný vstup vyžaduje text_preprocessing none a vypnutý strip diagnostických sekcí."
            raise ValueError(msg)
        return self
