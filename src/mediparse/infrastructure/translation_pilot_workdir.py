"""Pracovní soubory pilotu překladu obsahující texty a identifikátory zpráv."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal

from pydantic import BaseModel, ConfigDict, NonNegativeInt, PositiveInt

from mediparse.domain.digest import CommitSha, Sha256
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.translation_pilot import (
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
    note_outputs,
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


class _Request(BaseModel):
    model_config = _LENIENT

    note_id: str
    key: str
    source_sha256: Sha256


class _Splitting(BaseModel):
    model_config = _LENIENT

    mid_section_parts: NonNegativeInt


class _Plan(BaseModel):
    model_config = _LENIENT

    model: str
    revision: CommitSha
    dtype: str
    decoding: dict[str, object]
    masking: Literal["[[n]]"] | None = None
    window: PositiveInt
    max_model_len: PositiveInt
    splitting: _Splitting
    requests: tuple[_Request, ...]


class _RunLine(TranslationRunLine):
    # Producent navíc zapisuje celkovou paměť GPU, kterou pilot nepublikuje.
    model_config = _LENIENT


def read_pilot_workdir(
    root: Path, source: Path, script: TranslationScript
) -> PilotWorkdir:
    """Načte plán, změří kvalitu výstupů a vrátí doménová fakta bez textů.

    Returns:
        Doménové vstupy pilotu.

    Raises:
        InvalidInputError: Soubor chybí, nelze ho číst nebo neodpovídá schématu.
    """
    plan = parse_file(root / REQUESTS_NAME, _Plan.model_validate_json)
    runs = parse_file(root / RUNS_NAME, parse_lines(_RunLine))
    outputs = note_outputs(root, plan.requests)
    notes: list[NoteTranslation] = []
    sources: dict[str, str] = {}
    for request in plan.requests:
        if (
            request.note_id in sources
            and sources[request.note_id] != request.source_sha256
        ):
            msg = "Požadavky zprávy nemají stejný otisk zdroje."
            raise InvalidInputError(msg)
        sources[request.note_id] = request.source_sha256
    for note_id, parts in outputs.items():
        text = _source_text(source / f"{note_id}.txt", sources[note_id])
        notes.append(
            script.assemble(
                parts,
                text,
                note_id=note_id,
                source_sha256=sources[note_id],
                masked=plan.masking is not None,
            )
        )
    return PilotWorkdir(
        requests_sha256=file_sha256(root / REQUESTS_NAME),
        outputs_sha256=file_sha256(root / OUTPUTS_NAME),
        model=plan.model,
        revision=plan.revision,
        dtype=plan.dtype,
        decoding=json.dumps(plan.decoding, sort_keys=True, separators=(",", ":")),
        masking=plan.masking,
        window=plan.window,
        max_model_len=plan.max_model_len,
        mid_section_parts=plan.splitting.mid_section_parts,
        notes=tuple(notes),
        runs=tuple(TranslationRunLine(**run.model_dump()) for run in runs),
        batches=parse_file(root / BATCHES_NAME, parse_lines(TranslationBatch)),
    )


def _source_text(path: Path, digest: str) -> str:
    try:
        raw = path.read_bytes()
        text = raw.decode("utf-8")
    except (OSError, UnicodeDecodeError):
        msg = "Zdrojovou zprávu nelze přečíst."
        raise InvalidInputError(msg) from None
    if hashlib.sha256(raw).hexdigest() != digest or not text.strip():
        msg = "Zdrojová zpráva je prázdná nebo má jiný otisk."
        raise InvalidInputError(msg)
    return text


@dataclass(frozen=True)
class FilePilotWorkdirs:
    """Souborové pracovní adresáře pilotu překladu."""

    roots: Sequence[Path]
    source: Path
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
