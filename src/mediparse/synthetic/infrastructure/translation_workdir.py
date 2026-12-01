"""Pracovní adresář překladu na disku: požadavky, běhy a výstupy ve tvaru, jaký píše translation/."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from itertools import chain
from pathlib import Path
from typing import Final

from pydantic import BaseModel, ConfigDict, PositiveInt

from mediparse.domain.digest import CommitSha, Sha256
from mediparse.domain.inputs import InvalidInputError
from mediparse.infrastructure.file_digest import file_sha256
from mediparse.infrastructure.input_file import parse_file
from mediparse.infrastructure.json_file import parse_lines
from mediparse.infrastructure.translation_outputs import (
    REQUESTS_NAME,
    RUNS_NAME,
    note_outputs,
)
from mediparse.synthetic.domain.corpus_provenance import (
    Decoding,
    Masking,
    Translation,
    TranslationRun,
)
from mediparse.synthetic.domain.translation_consistency import TranslatedNote

WORKDIR_PATH: Final = Path("build/translation")
_LENIENT: Final = ConfigDict(
    frozen=True, extra="ignore", strict=True, hide_input_in_errors=True
)


class _Request(BaseModel):
    model_config = _LENIENT

    note_id: str
    key: str
    source_sha256: Sha256


class _Plan(BaseModel):
    model_config = _LENIENT

    model: str
    revision: CommitSha
    dtype: str
    window: PositiveInt
    decoding: Decoding
    requests: tuple[_Request, ...]
    masking: Masking | None = None


class _RunLine(BaseModel):
    model_config = _LENIENT

    started: datetime
    requests_sha256: Sha256
    script_sha256: Sha256
    gpu: str
    cuda: str
    packages: dict[str, str]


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
        plan = self._plan()
        runs = self._runs()
        started = sorted({
            output.run
            for output in chain.from_iterable(
                note_outputs(self.root, plan.requests).values()
            )
        })
        unknown = [moment.isoformat() for moment in started if moment not in runs]
        if unknown:
            msg = f"Výstupy pocházejí z běhů, které {RUNS_NAME} nezná: {', '.join(unknown)}."
            raise InvalidInputError(msg)
        return Translation(
            model=plan.model,
            revision=plan.revision,
            dtype=plan.dtype,
            window=plan.window,
            decoding=plan.decoding,
            requests_sha256=file_sha256(self.root / REQUESTS_NAME),
            runs=tuple(runs[moment] for moment in started),
            marker_mismatches=(),
            masking=plan.masking,
        )

    def notes(self) -> tuple[TranslatedNote, ...]:
        """Zprávy z požadavků s přeloženými částmi v pořadí požadavků.

        Returns:
            Zprávy v pořadí prvního požadavku; u klíče platí poslední výstup.
        """
        plan = self._plan()
        outputs = note_outputs(self.root, plan.requests)
        sources: dict[str, str] = {}
        for request in plan.requests:
            sources.setdefault(request.note_id, request.source_sha256)
        return tuple(
            TranslatedNote(
                note_id, sources[note_id], tuple(output.text for output in parts)
            )
            for note_id, parts in outputs.items()
        )

    def _plan(self) -> _Plan:
        return parse_file(self.root / REQUESTS_NAME, _Plan.model_validate_json)

    def _runs(self) -> dict[datetime, TranslationRun]:
        lines = parse_file(self.root / RUNS_NAME, parse_lines(_RunLine))
        return {line.started: TranslationRun(**line.model_dump()) for line in lines}
