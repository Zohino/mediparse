"""Vazba čteného českého korpusu na ověřenou provenanci překladu."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from mediparse.domain.run_manifest import ensure_lineage

if TYPE_CHECKING:
    from mediparse.application.ports.provenance import Artifact, LoadedInput
    from mediparse.domain.translation_manifest import TranslationCorpusManifest


@dataclass(frozen=True)
class TranslatedCorpusLineage:
    """Odmítne korpus, jehož obsah neodpovídá ověřenému překladu."""

    manifest: LoadedInput[TranslationCorpusManifest]
    corpus: Artifact

    def run(self) -> None:
        """Ověří shodu otisku korpusu s manifestem překladu."""
        ensure_lineage(
            self.manifest.read().value,
            {"corpus_sha256": self.corpus.sha256()},
            subject="Český korpus neodpovídá ověřené provenanci překladu",
        )
