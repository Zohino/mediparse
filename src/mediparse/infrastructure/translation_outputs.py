"""Sdílené čtení výstupů překladu v pořadí požadavků plánu."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Final

from pydantic import BaseModel, ConfigDict

from mediparse.domain.digest import Sha256
from mediparse.domain.inputs import InvalidInputError
from mediparse.infrastructure.input_file import parse_file
from mediparse.infrastructure.json_file import parse_lines

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

REQUESTS_NAME: Final = "requests.json"
MARKERS_NAME: Final = "markers.json"
RUNS_NAME: Final = "runs.jsonl"
OUTPUTS_NAME: Final = "outputs.jsonl"


class TranslationRequest(BaseModel):
    """Požadovaná část zprávy s otiskem původního zdroje."""

    model_config = ConfigDict(
        frozen=True, strict=True, extra="ignore", hide_input_in_errors=True
    )

    note_id: str
    key: str
    source_sha256: Sha256


class TranslationOutput(BaseModel):
    """Výstup části bez úniku vstupního textu při chybě schématu."""

    model_config = ConfigDict(
        frozen=True, strict=True, extra="ignore", hide_input_in_errors=True
    )

    key: str
    run: datetime
    text: str
    finish_reason: str | None = None


def note_outputs(
    root: Path, requests: Sequence[TranslationRequest]
) -> dict[str, tuple[TranslationOutput, ...]]:
    """Načte poslední výstup pro klíč a seskupí části v pořadí plánu.

    Returns:
        Zprávy v pořadí prvního požadavku, části v pořadí plánu.

    Raises:
        InvalidInputError: Soubor je neplatný nebo požadavku chybí výstup.
    """
    outputs = {
        output.key: output
        for output in parse_file(root / OUTPUTS_NAME, parse_lines(TranslationOutput))
    }
    grouped: dict[str, list[TranslationOutput]] = {}
    for request in requests:
        if request.key not in outputs:
            msg = "Chybí výstup překladu pro požadavek."
            raise InvalidInputError(msg)
        grouped.setdefault(request.note_id, []).append(outputs[request.key])
    return {note_id: tuple(parts) for note_id, parts in grouped.items()}


def note_sources(requests: Sequence[TranslationRequest]) -> dict[str, str]:
    """Seskupí zdroje zpráv a odmítne různé otisky částí téže zprávy.

    Returns:
        Otisk zdroje pro každou zprávu.

    Raises:
        InvalidInputError: Části jedné zprávy nemají stejný otisk zdroje.
    """
    sources: dict[str, str] = {}
    for request in requests:
        if (
            request.note_id in sources
            and sources[request.note_id] != request.source_sha256
        ):
            msg = "Požadavky zprávy nemají stejný otisk zdroje."
            raise InvalidInputError(msg)
        sources[request.note_id] = request.source_sha256
    return sources
