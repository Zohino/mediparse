"""Nainstalované lemmatizátory s přípravou knihovny oddělenou od načtení modelu."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.language import Language
from mediparse.infrastructure.file_digest import file_sha256
from mediparse.infrastructure.morphodita_lemmatizer import MorphoditaLemmatizer
from mediparse.infrastructure.morphodita_model import CZECH_TAGGER

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from mediparse.infrastructure.spacy_lemmatizer import SpacyLemmatizer

MODEL_PACKAGE: Final = "en-core-web-sm"
LEMMATIZER_PACKAGES: Final = ("ufal.morphodita", "spacy", MODEL_PACKAGE)


@dataclass(frozen=True)
class InstalledLemmatizerSource:
    """Připravené načtení modelu bez importu knihovny v měřeném okně."""

    loader: Callable[[], MorphoditaLemmatizer | SpacyLemmatizer]

    def load(self) -> MorphoditaLemmatizer | SpacyLemmatizer:
        """Načte připravený model.

        Returns:
            Lemmatizátor pro opakovaná volání.
        """
        return self.loader()


@dataclass(frozen=True)
class InstalledLemmatizers:
    """Výběr nainstalovaného modelu a kontrola jeho dostupnosti."""

    root: Path

    def prepare(self, language: Language) -> InstalledLemmatizerSource:
        """Importuje knihovnu a ověří český tagger před měřením.

        Returns:
            Zdroj načítající model až v měřeném okně.

        Raises:
            InvalidInputError: Otisk českého taggeru nesouhlasí nebo soubor chybí.
        """
        if language is Language.CS:
            path = self.root / CZECH_TAGGER.path
            if not path.is_file() or file_sha256(path) != CZECH_TAGGER.sha256:
                msg = f"Model MorphoDiTa {path} chybí nebo má jiný otisk. Nainstalujte jej příkazem pixi run --frozen mediparse-morphodita-model."
                raise InvalidInputError(msg)
            return InstalledLemmatizerSource(lambda: MorphoditaLemmatizer.load(path))
        # spaCy načítá i závislosti sítě; ostatním podobám by zkreslilo měření paměti.
        from mediparse.infrastructure.spacy_lemmatizer import SpacyLemmatizer  # ruff: ignore[import-outside-top-level]

        return InstalledLemmatizerSource(SpacyLemmatizer.load)
