"""Pracovní adresář překladu na disku: požadavky, běhy a výstupy ve tvaru, jaký píše translation/."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

from mediparse.domain.inputs import InvalidInputError
from mediparse.infrastructure.translation_workdir import (
    TranslationRequest,
    note_parts,
    read_plan,
    read_runs,
    requests_sha256,
)
from mediparse.synthetic.domain.corpus_provenance import (
    Translation,
    TranslationRun,
)
from mediparse.synthetic.domain.translation_consistency import TranslatedNote

if TYPE_CHECKING:
    from datetime import datetime

    from mediparse.domain.translation_plan import PlanHeader

WORKDIR_PATH: Final = Path("build/translation")


@dataclass(frozen=True)
class TranslationWorkdir:
    """Pracovní adresář překladu; chybějící nebo neplatný soubor je chybný vstup."""

    root: Path

    def translation(self) -> Translation:
        """Vstupy překladu z požadavků, běhů a výstupů; nesoulady značek doplňuje use case.

        Returns:
            Provenance překladu s běhy, z nichž pochází výstup pro klíč požadavku.

        Raises:
            InvalidInputError: Soubor chybí či neodpovídá schématu, požadavek nemá
                výstup nebo výstup pochází z běhu, který záznamy běhů neznají.
        """
        header, requests = self._read_plan()
        runs = self._runs()
        started = sorted({
            output.run
            for _, parts in note_parts(self.root, requests)
            for output in parts
        })
        unknown = [moment.isoformat() for moment in started if moment not in runs]
        if unknown:
            msg = f"Výstupy pocházejí z běhů, které záznamy běhů neznají: {', '.join(unknown)}."
            raise InvalidInputError(msg)
        return Translation(
            model=header.model,
            revision=header.revision,
            dtype=header.dtype,
            window=header.window,
            max_model_len=header.max_model_len,
            decoding=header.decoding,
            requests_sha256=requests_sha256(self.root),
            runs=tuple(runs[moment] for moment in started),
            marker_mismatches=(),
            masking=header.masking,
        )

    def notes(self) -> tuple[TranslatedNote, ...]:
        """Zprávy z požadavků s přeloženými částmi v pořadí požadavků.

        Returns:
            Zprávy v pořadí prvního požadavku; u klíče platí poslední výstup.
        """
        _, requests = self._read_plan()
        return tuple(
            TranslatedNote(
                group[0].note_id,
                group[0].source_sha256,
                tuple(output.text for output in parts),
            )
            for group, parts in note_parts(self.root, requests)
        )

    def _read_plan(self) -> tuple[PlanHeader, tuple[TranslationRequest, ...]]:
        header, requests = read_plan(self.root, TranslationRequest)
        return header, tuple(requests)

    def _runs(self) -> dict[datetime, TranslationRun]:
        lines = read_runs(self.root)
        return {
            line.started: TranslationRun.model_validate(
                line.model_dump(include=set(TranslationRun.model_fields))
            )
            for line in lines
        }
