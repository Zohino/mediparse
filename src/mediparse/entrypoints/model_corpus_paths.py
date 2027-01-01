"""Konvenční cesty korpusu bez skládání datových adaptérů."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Self

from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.language import Language
from mediparse.infrastructure.diagnosis_candidates_file import CANDIDATES_PATH
from mediparse.infrastructure.section_lexicon_config import SECTION_LEXICON_PATH

if TYPE_CHECKING:
    from pathlib import Path


@dataclass(frozen=True, kw_only=True)
class ModelCorpusPaths:
    """Sdílené cesty korpusu; konfigurace jsou relativní ke kořeni repa."""

    cohort: Path
    lemmas: Path
    candidates: Path
    lexicon: Path
    split: Path
    translation: Path | None = None
    lemmatization: Path | None = None

    @classmethod
    def by_convention(
        cls,
        *,
        data: Path,
        language: Language = Language.EN,
        results: Path | None = None,
    ) -> Self:
        """Odvodí vstupy modelových kroků z kořene dat.

        Returns:
            Cesty korpusu a konfigurací repozitáře.

        Raises:
            InvalidInputError: České cesty nemají kořen výsledků.
        """
        if language is Language.CS and results is None:
            msg = "Český korpus vyžaduje kořen výsledků."
            raise InvalidInputError(msg)
        return cls(
            cohort=data
            / ("cohort-cs.parquet" if language is Language.CS else "cohort.parquet"),
            lemmas=data / f"lemmas-{language}.parquet",
            translation=results / "translation/cohort.json"
            if language is Language.CS and results is not None
            else None,
            lemmatization=results / "lemmatization/cs.json"
            if language is Language.CS and results is not None
            else None,
            split=data / "splits.parquet",
            candidates=CANDIDATES_PATH,
            lexicon=SECTION_LEXICON_PATH,
        )

    @property
    def data(self) -> tuple[Path, Path, Path]:
        """Vrátí vstupy pod DUA; stráž volá vstupní bod před načtením configu.

        Lexikon a kandidáti jsou konfigurace z repozitáře.
        """
        return self.cohort, self.lemmas, self.split
