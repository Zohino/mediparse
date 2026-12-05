"""Pracovní soubory pilotu překladu obsahující texty a identifikátory zpráv."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

# Pydantic vyhodnocuje typ zděděného pole při sestavení modelu za běhu.
from pydantic import NonNegativeInt, PositiveInt  # ruff: ignore[typing-only-third-party-import]

from mediparse.domain.translation_pilot import (
    NoteTranslation,
    PilotWorkdir,
)
from mediparse.infrastructure.translation_workdir import (
    TranslationRequest,
    note_parts,
    outputs_sha256,
    read_batches,
    read_plan,
    read_runs,
    requests_sha256,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from mediparse.infrastructure.note_texts_parquet import NoteTextTable
    from mediparse.infrastructure.translation_script import TranslationScript


class _PilotRequest(TranslationRequest):
    id: str
    markers: NonNegativeInt
    content_chars: PositiveInt
    mid_section: bool


def read_pilot_workdir(
    root: Path, source: NoteTextTable, script: TranslationScript
) -> PilotWorkdir:
    """Načte plán, změří kvalitu výstupů a vrátí doménová fakta bez textů.

    Returns:
        Doménové vstupy pilotu.

    Raises:
        InvalidInputError: Soubor chybí, nelze ho číst nebo neodpovídá schématu.
    """
    header, stream = read_plan(root, _PilotRequest)
    requests = tuple(stream)
    notes: list[NoteTranslation] = []
    for group, parts in note_parts(root, requests):
        first = group[0]
        text = source.read(first.note_id, first.source_sha256)
        notes.append(
            script.assemble(
                parts,
                text,
                note_id=first.note_id,
                source_sha256=first.source_sha256,
                parts=[
                    {"markers": request.markers, "content_chars": request.content_chars}
                    for request in group
                ],
            )
        )
    return PilotWorkdir(
        requests_sha256=requests_sha256(root),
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
        runs=read_runs(root),
        batches=read_batches(root),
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
