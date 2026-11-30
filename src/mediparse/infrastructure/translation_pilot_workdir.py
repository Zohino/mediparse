"""Pracovní soubory pilotu překladu obsahující texty a identifikátory zpráv."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from pydantic import BaseModel, ConfigDict, PositiveInt

from mediparse.domain.digest import CommitSha
from mediparse.domain.translation_pilot import (
    PilotWorkdir,
    TranslationBatch,
    TranslationRunLine,
)
from mediparse.infrastructure.file_digest import file_sha256
from mediparse.infrastructure.input_file import parse_file
from mediparse.infrastructure.json_file import parse_lines

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from pathlib import Path

REQUESTS_NAME: Final = "requests.json"
RUNS_NAME: Final = "runs.jsonl"
BATCHES_NAME: Final = "batches.jsonl"

_LENIENT: Final = ConfigDict(
    frozen=True, strict=True, extra="ignore", allow_inf_nan=False
)


class _Request(BaseModel):
    model_config = _LENIENT

    note_id: str


class _Plan(BaseModel):
    model_config = _LENIENT

    model: str
    revision: CommitSha
    window: PositiveInt
    requests: tuple[_Request, ...]


class _RunLine(TranslationRunLine):
    # Producent navíc zapisuje celkovou paměť GPU, kterou pilot nepublikuje.
    model_config = _LENIENT


def read_pilot_workdir(root: Path) -> PilotWorkdir:
    """Načte plán a měření bez textů překladů.

    Returns:
        Doménové vstupy pilotu.

    Raises:
        InvalidInputError: Soubor chybí, nelze ho číst nebo neodpovídá schématu.
    """
    plan = parse_file(root / REQUESTS_NAME, _Plan.model_validate_json)
    runs = parse_file(root / RUNS_NAME, parse_lines(_RunLine))
    return PilotWorkdir(
        requests_sha256=file_sha256(root / REQUESTS_NAME),
        model=plan.model,
        revision=plan.revision,
        window=plan.window,
        note_ids=tuple(request.note_id for request in plan.requests),
        runs=tuple(TranslationRunLine(**run.model_dump()) for run in runs),
        batches=parse_file(root / BATCHES_NAME, parse_lines(TranslationBatch)),
    )


def write_note_texts(directory: Path, notes: Iterable[tuple[str, str]]) -> int:
    """Zapíše zprávy v UTF-8 do samostatných textových souborů.

    Returns:
        Počet zapsaných zpráv.
    """
    directory.mkdir(parents=True, exist_ok=True)
    count = 0
    for note_id, text in notes:
        (directory / f"{note_id}.txt").write_text(text, encoding="utf-8")
        count += 1
    return count


@dataclass(frozen=True)
class FilePilotWorkdirs:
    """Souborové pracovní adresáře pilotu překladu."""

    roots: Sequence[Path]

    def read(self) -> Sequence[PilotWorkdir]:
        """Načte adresáře ve vstupním pořadí.

        Returns:
            Vstupy pilotu s provenancí.
        """
        return [read_pilot_workdir(root) for root in self.roots]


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
        """Zapíše texty do adresáře.

        Returns:
            Počet zapsaných zpráv.
        """
        return write_note_texts(self.directory, notes)
