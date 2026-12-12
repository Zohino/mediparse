"""Vazba čteného českého korpusu na ověřenou provenanci překladu."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.run_manifest import ensure_lineage

if TYPE_CHECKING:
    from mediparse.application.ports.provenance import (
        Artifact,
        LoadedInput,
        SyntheticOrigin,
    )
    from mediparse.domain.translation_manifest import TranslationCorpusManifest


@dataclass(frozen=True)
class TranslatedCorpusLineage:
    """Ověří obsah korpusu; chybějící manifest dovolí jen se značkou syntetiky.

    Bez značky syntetiky chybějící manifest znamená neověřený překlad,
    proto ho odmítáme i při chybě v předání cesty konzumentovi.
    """

    manifest: LoadedInput[TranslationCorpusManifest] | None
    corpus: Artifact
    origin: SyntheticOrigin

    def run(self) -> None:
        """Ověří otisk korpusu podle manifestu překladu.

        Raises:
            InvalidInputError: Neoznačenému korpusu chybí manifest nebo nesedí otisk.
        """
        if self.manifest is None:
            if self.origin.read() is None:
                msg = "Český korpus bez značky syntetiky nemá ověřenou provenanci překladu."
                raise InvalidInputError(msg)
            return
        ensure_lineage(
            self.manifest.read().value,
            {"corpus_sha256": self.corpus.sha256()},
            subject="Český korpus neodpovídá ověřené provenanci překladu",
        )
