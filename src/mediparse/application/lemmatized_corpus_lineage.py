"""Vazba českých lemmat na právě ověřenou kohortu."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from mediparse.domain.run_manifest import ensure_lineage

if TYPE_CHECKING:
    from mediparse.application.ports.provenance import Artifact, LoadedInput
    from mediparse.domain.language import Language
    from mediparse.domain.lemmatization import LemmatizationManifest


@dataclass(frozen=True)
class LemmatizedCorpusLineage:
    """Ověření jazyka i obou otisků manifestu lemmatizace."""

    manifest: LoadedInput[LemmatizationManifest]
    language: Language
    cohort: Artifact
    lemmas: Artifact

    def run(self) -> None:
        """Ověří, že lemmata vznikla právě z předané kohorty.

        Raises:
            InvalidInputError: Jazyk nebo otisk neodpovídá manifestu.
        """
        ensure_lineage(
            self.manifest.read().value,
            {
                "language": self.language,
                "source_sha256": self.cohort.sha256(),
                "corpus_sha256": self.lemmas.sha256(),
            },
            subject="Lemmata neodpovídají kohortě",
        )
