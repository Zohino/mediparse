"""Pracovní adresář překladu na disku: požadavky, běhy a výstupy ve tvaru, jaký píše translation/."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from typing import TYPE_CHECKING, Final

from pydantic import ConfigDict

from mediparse.domain.inputs import InvalidInputError
from mediparse.infrastructure.file_digest import file_sha256
from mediparse.infrastructure.input_file import parse_file
from mediparse.infrastructure.json_file import parse_lines
from mediparse.infrastructure.translation_outputs import (
    REQUESTS_NAME,
    RUNS_NAME,
    PlanHeader,
    TranslationRequest,
    note_outputs,
    note_sources,
    read_plan,
)
from mediparse.synthetic.domain.corpus_provenance import (
    Translation,
    TranslationRun,
)
from mediparse.synthetic.domain.translation_consistency import TranslatedNote

if TYPE_CHECKING:
    from datetime import datetime

WORKDIR_PATH: Final = Path("build/translation")
_LENIENT: Final = ConfigDict(
    frozen=True, extra="ignore", strict=True, hide_input_in_errors=True
)


class _RunLine(TranslationRun):
    model_config = _LENIENT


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
                výstup nebo výstup pochází z běhu, který runs.jsonl nezná.
        """
        header, requests = self._read_plan()
        runs = self._runs()
        started = sorted({
            output.run
            for output in chain.from_iterable(
                note_outputs(self.root, requests).values()
            )
        })
        unknown = [moment.isoformat() for moment in started if moment not in runs]
        if unknown:
            msg = f"Výstupy pocházejí z běhů, které {RUNS_NAME} nezná: {', '.join(unknown)}."
            raise InvalidInputError(msg)
        return Translation(
            model=header.model,
            revision=header.revision,
            dtype=header.dtype,
            window=header.window,
            max_model_len=header.max_model_len,
            decoding=header.decoding,
            requests_sha256=file_sha256(self.root / REQUESTS_NAME),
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
        outputs = note_outputs(self.root, requests)
        sources = note_sources(requests)
        return tuple(
            TranslatedNote(
                note_id, sources[note_id], tuple(output.text for output in parts)
            )
            for note_id, parts in outputs.items()
        )

    def _read_plan(self) -> tuple[PlanHeader, tuple[TranslationRequest, ...]]:
        return read_plan(self.root / REQUESTS_NAME, TranslationRequest)

    def _runs(self) -> dict[datetime, TranslationRun]:
        lines = parse_file(self.root / RUNS_NAME, parse_lines(_RunLine))
        return {line.started: TranslationRun(**line.model_dump()) for line in lines}
