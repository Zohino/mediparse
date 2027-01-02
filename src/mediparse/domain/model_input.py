"""Volby vstupu modelu: ablace diagnostických sekcí a úroveň předzpracování textu."""

from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, model_validator

from mediparse.domain.inputs import InvalidInputError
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


class TextForm(StrEnum):
    """Podoba textu laděná samostatně pro každý stupeň."""

    ORIGINAL = "original"
    DICTIONARY = "dictionary"
    LEMMAS = "lemmas"

    @property
    def lemmatized(self) -> bool:
        """Zda podoba používá základní tvary slov."""
        return self is TextForm.LEMMAS

    def preprocessing(self, screened: TextPreprocessing) -> TextPreprocessing:
        """Určí úroveň přepisu reprezentace.

        Returns:
            Předkolem určený přepis u slovníkové podoby, jinak žádný.
        """
        return screened if self is TextForm.DICTIONARY else TextPreprocessing.NONE


_ALLOWED_TEXT_FORMS = {
    Language.EN: (TextForm.DICTIONARY, TextForm.ORIGINAL),
    Language.CS: (TextForm.LEMMAS, TextForm.ORIGINAL),
}


def ensure_text_form(language: Language, text_form: TextForm) -> None:
    """Ověří povolenou podobu vstupu jazyka.

    Raises:
        InvalidInputError: Podoba není pro jazyk povolena.
    """
    allowed = _ALLOWED_TEXT_FORMS[language]
    if text_form not in allowed:
        msg = f"Jazyk {language}: povolené podoby textu jsou {', '.join(allowed)}."
        raise InvalidInputError(msg)


class ModelInput(BaseModel):
    """Sdílené volby vstupu pro řádek matice a config tréninku."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    strip_diagnostic_sections: bool
    text_preprocessing: TextPreprocessing
    lemmatized: bool

    @model_validator(mode="after")
    def _lemmatization_requires_plain_text(self) -> Self:
        if self.lemmatized and (
            self.text_preprocessing is not TextPreprocessing.NONE
            or self.strip_diagnostic_sections
        ):
            msg = "Lemmatizovaný vstup vyžaduje text_preprocessing none a vypnutý strip diagnostických sekcí."
            raise ValueError(msg)
        return self
