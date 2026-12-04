"""Pracovní soubory pilotu překladu obsahující texty a identifikátory zpráv."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Final

import pyarrow as pa
from pydantic import ConfigDict, NonNegativeInt, PositiveInt

from mediparse.domain.digest import text_sha256
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.translation_pilot import (
    Filling,
    NoteTranslation,
    PilotWorkdir,
    TranslationBatch,
    TranslationRunLine,
)
from mediparse.infrastructure.file_digest import file_sha256
from mediparse.infrastructure.input_file import parse_file
from mediparse.infrastructure.json_file import parse_lines
from mediparse.infrastructure.note_texts_parquet import ParquetNoteTexts
from mediparse.infrastructure.parquet_file import write_table
from mediparse.infrastructure.translation_outputs import (
    OUTPUTS_NAME,
    REQUESTS_NAME,
    RUNS_NAME,
    TranslationRequest,
    note_outputs,
    note_sources,
    read_plan,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from pathlib import Path

    from mediparse.infrastructure.translation_script import TranslationScript

BATCHES_NAME: Final = "batches.jsonl"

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
    header, requests = read_plan(root / REQUESTS_NAME, _PilotRequest)
    requests_sha256 = file_sha256(root / REQUESTS_NAME)
    runs = parse_file(root / RUNS_NAME, parse_lines(_RunLine))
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
        outputs_sha256=file_sha256(root / OUTPUTS_NAME),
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
        batches=parse_file(root / BATCHES_NAME, parse_lines(TranslationBatch)),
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


@dataclass(frozen=True)
class NoteTextTable:
    """Tabulka textů vzorku s jednou načteným indexem zdroje."""

    path: Path

    @cached_property
    def _texts(self) -> dict[str, str]:
        return dict(
            pair for batch in ParquetNoteTexts(self.path).batches() for pair in batch
        )

    def read(self, note_id: str, sha256: str) -> str:
        """Přečte neprázdný zdroj a ověří otisk textu v UTF-8.

        Returns:
            Text zdrojové zprávy.

        Raises:
            InvalidInputError: Zdroj nelze přečíst, je prázdný nebo má jiný otisk.
        """
        try:
            text = self._texts[note_id]
        except (InvalidInputError, KeyError):
            msg = "Zdrojovou zprávu nelze přečíst."
            raise InvalidInputError(msg) from None
        if text_sha256(text) != sha256 or not text.strip():
            msg = "Zdrojová zpráva je prázdná nebo má jiný otisk."
            raise InvalidInputError(msg)
        return text

    def has_texts(self) -> bool:
        """Zjistí přítomnost výstupní tabulky.

        Returns:
            Zda soubor existuje.
        """
        return self.path.exists()

    def write(self, notes: Iterable[tuple[str, str]]) -> int:
        """Zapíše vzorek seřazený podle identifikátorů.

        Returns:
            Počet zapsaných zpráv.
        """
        rows = sorted(notes)
        write_table(
            self.path,
            {
                "note_id": [note_id for note_id, _ in rows],
                "text": [text for _, text in rows],
            },
            pa.schema([
                pa.field("note_id", pa.string(), nullable=False),
                pa.field("text", pa.string(), nullable=False),
            ]),
        )
        return len(rows)
