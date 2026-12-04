"""Pracovní soubory pilotu překladu obsahující texty a identifikátory zpráv."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from pydantic import ConfigDict, NonNegativeInt, PositiveInt

from mediparse.domain.translation_pilot import (
    NoteTranslation,
    PilotWorkdir,
    TranslationBatch,
    TranslationRunLine,
)

# Pydantic vyhodnocuje typ zděděného pole při sestavení modelu za běhu.
from mediparse.domain.translation_plan import Filling  # ruff: ignore[typing-only-first-party-import]
from mediparse.infrastructure.file_digest import file_sha256
from mediparse.infrastructure.translation_workdir import (
    BATCHES_NAME,
    REQUESTS_NAME,
    RUNS_NAME,
    TranslationRequest,
    note_outputs,
    note_sources,
    outputs_sha256,
    read_plan,
    read_records,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from mediparse.infrastructure.note_texts_parquet import NoteTextTable
    from mediparse.infrastructure.translation_script import TranslationScript

_LENIENT: Final = ConfigDict(
    frozen=True,
    strict=True,
    extra="ignore",
    allow_inf_nan=False,
    hide_input_in_errors=True,
)


class _PilotRequest(TranslationRequest):
    id: str
    markers: NonNegativeInt
    content_chars: PositiveInt
    mid_section: bool


class _RunLine(TranslationRunLine):
    # Producent navíc zapisuje celkovou paměť GPU, kterou pilot nepublikuje.
    model_config = _LENIENT

    # Běhy pilotů S51 a S61a pole nemají a všechny plnily pevně.
    filling: Filling = "fixed"


def read_pilot_workdir(
    root: Path, source: NoteTextTable, script: TranslationScript
) -> PilotWorkdir:
    """Načte plán, změří kvalitu výstupů a vrátí doménová fakta bez textů.

    Returns:
        Doménové vstupy pilotu.

    Raises:
        InvalidInputError: Soubor chybí, nelze ho číst nebo neodpovídá schématu.
    """
    header, stream = read_plan(root / REQUESTS_NAME, _PilotRequest)
    requests = tuple(stream)
    requests_sha256 = file_sha256(root / REQUESTS_NAME)
    runs = read_records(root, RUNS_NAME, _RunLine)
    outputs = note_outputs(root, requests)
    notes: list[NoteTranslation] = []
    sources = note_sources(requests)
    for note_id, parts in outputs.items():
        text = source.read(note_id, sources[note_id])
        notes.append(
            script.assemble(
                parts,
                text,
                note_id=note_id,
                source_sha256=sources[note_id],
                parts=[
                    {"markers": request.markers, "content_chars": request.content_chars}
                    for request in requests
                    if request.note_id == note_id
                ],
            )
        )
    return PilotWorkdir(
        requests_sha256=requests_sha256,
        outputs_sha256=outputs_sha256(root),
        model=header.model,
        revision=header.revision,
        dtype=header.dtype,
        decoding=header.decoding,
        masking=header.masking,
        window=header.window,
        max_model_len=header.max_model_len,
        mid_section_parts=sum(request.mid_section for request in requests),
        unique_requests=len({request.key for request in requests}),
        notes=tuple(notes),
        runs=tuple(TranslationRunLine(**run.model_dump()) for run in runs),
        batches=read_records(root, BATCHES_NAME, TranslationBatch),
    )


@dataclass(frozen=True)
class FilePilotWorkdirs:
    """Souborové pracovní adresáře pilotu překladu."""

    roots: Sequence[Path]
    source: NoteTextTable
    script: TranslationScript

    def read(self) -> Sequence[PilotWorkdir]:
        """Načte adresáře ve vstupním pořadí.

        Returns:
            Vstupy pilotu s provenancí.
        """
        return [
            read_pilot_workdir(root, self.source, self.script) for root in self.roots
        ]
