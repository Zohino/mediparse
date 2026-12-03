"""Pracovní soubory pilotu překladu obsahující texty a identifikátory zpráv."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from pydantic import BaseModel, ConfigDict, NonNegativeInt, PositiveInt

from mediparse.domain.digest import CommitSha, Sha256
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.translation_pilot import (
    Filling,
    NoteTranslation,
    PilotWorkdir,
    TranslationBatch,
    TranslationRunLine,
)
from mediparse.domain.translation_plan import Decoding, Masking
from mediparse.infrastructure.file_digest import file_sha256
from mediparse.infrastructure.input_file import parse_file
from mediparse.infrastructure.json_file import parse_lines
from mediparse.infrastructure.translation_outputs import (
    OUTPUTS_NAME,
    PARTS_NAME,
    REQUESTS_NAME,
    RUNS_NAME,
    TranslationRequest,
    note_outputs,
    note_sources,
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


class _Splitting(BaseModel):
    model_config = _LENIENT

    mid_section_parts: NonNegativeInt


class _PilotRequest(TranslationRequest):
    id: str


class _PartFact(BaseModel):
    model_config = _LENIENT

    markers: NonNegativeInt
    content_chars: PositiveInt


class _PartFacts(BaseModel):
    model_config = _LENIENT

    requests_sha256: Sha256
    parts: dict[str, _PartFact]


class _Plan(BaseModel):
    model_config = _LENIENT

    model: str
    revision: CommitSha
    dtype: str
    decoding: Decoding
    masking: Masking | None = None
    window: PositiveInt
    max_model_len: PositiveInt
    splitting: _Splitting
    requests: tuple[_PilotRequest, ...]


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
    plan = parse_file(root / REQUESTS_NAME, _Plan.model_validate_json)
    requests_sha256 = file_sha256(root / REQUESTS_NAME)
    part_markers = parse_file(root / PARTS_NAME, _PartFacts.model_validate_json)
    request_ids = {request.id for request in plan.requests}
    if (
        part_markers.requests_sha256 != requests_sha256
        or set(part_markers.parts) != request_ids
    ):
        msg = "Fakta o částech (parts.json) chybí nebo nepatří k plánu, připravte plán znovu prepare.py."
        raise InvalidInputError(msg)
    runs = parse_file(root / RUNS_NAME, parse_lines(_RunLine))
    outputs = note_outputs(root, plan.requests)
    notes: list[NoteTranslation] = []
    sources = note_sources(plan.requests)
    for note_id, parts in outputs.items():
        text = source.read(note_id, sources[note_id])
        notes.append(
            script.assemble(
                parts,
                text,
                note_id=note_id,
                source_sha256=sources[note_id],
                source_content=[
                    part_markers.parts[request.id].content_chars
                    for request in plan.requests
                    if request.note_id == note_id
                ],
                markers=[
                    part_markers.parts[request.id].markers
                    for request in plan.requests
                    if request.note_id == note_id
                ],
            )
        )
    return PilotWorkdir(
        requests_sha256=requests_sha256,
        outputs_sha256=file_sha256(root / OUTPUTS_NAME),
        parts_sha256=file_sha256(root / PARTS_NAME),
        model=plan.model,
        revision=plan.revision,
        dtype=plan.dtype,
        decoding=plan.decoding,
        masking=plan.masking,
        window=plan.window,
        max_model_len=plan.max_model_len,
        mid_section_parts=plan.splitting.mid_section_parts,
        unique_requests=len({request.key for request in plan.requests}),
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
