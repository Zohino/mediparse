"""Pracovní soubory pilotu překladu obsahující texty a identifikátory zpráv."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from pydantic import ConfigDict, NonNegativeInt, PositiveInt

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
    root: Path, source: NoteTextDirectory, script: TranslationScript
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
    source: NoteTextDirectory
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
class NoteTextDirectory:
    """Adresář samostatných textových souborů vzorku."""

    directory: Path

    def read(self, note_id: str, sha256: str) -> str:
        """Přečte neprázdný zdroj v UTF-8 a ověří otisk jeho původních bajtů.

        Returns:
            Text zdrojové zprávy.

        Raises:
            InvalidInputError: Zdroj nelze přečíst, je prázdný nebo má jiný otisk.
        """
        try:
            raw = (self.directory / f"{note_id}.txt").read_bytes()
            text = raw.decode("utf-8")
        except (OSError, UnicodeDecodeError):
            msg = "Zdrojovou zprávu nelze přečíst."
            raise InvalidInputError(msg) from None
        if hashlib.sha256(raw).hexdigest() != sha256 or not text.strip():
            msg = "Zdrojová zpráva je prázdná nebo má jiný otisk."
            raise InvalidInputError(msg)
        return text

    def has_texts(self) -> bool:
        """Zjistí, zda adresář obsahuje texty.

        Returns:
            Přítomnost alespoň jednoho souboru s příponou txt.
        """
        return any(self.directory.glob("*.txt"))

    def write(self, notes: Iterable[tuple[str, str]]) -> int:
        """Zapíše zprávy v UTF-8 do samostatných textových souborů.

        Returns:
            Počet zapsaných zpráv.
        """
        self.directory.mkdir(parents=True, exist_ok=True)
        count = 0
        for note_id, text in notes:
            (self.directory / f"{note_id}.txt").write_text(text, encoding="utf-8")
            count += 1
        return count
