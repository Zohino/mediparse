"""Společné sestavení extrakčních cest ve vstupních bodech."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

from mediparse.application.extraction_lineage import MethodSlots
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.note_slots import SlotManifest
from mediparse.infrastructure.file_digest import FileArtifact, LoadedFile
from mediparse.infrastructure.input_file import parse_file

if TYPE_CHECKING:
    from pathlib import Path


def extraction_methods(
    methods: tuple[str, ...], slots: tuple[Path, ...], manifests: tuple[Path, ...]
) -> dict[str, MethodSlots]:
    """Ověří délky a složí adaptéry bez čtení vstupních souborů.

    Returns:
        Vstupy cest s loadery manifestů.

    Raises:
        InvalidInputError: Seznamy cest mají různé délky.
    """
    if not len(methods) == len(slots) == len(manifests):
        msg = "methods, slots a slots_manifests musí mít stejnou délku."
        raise InvalidInputError(msg)
    return {
        method: MethodSlots(
            FileArtifact(path),
            LoadedFile(
                manifest, partial(parse_file, parse=SlotManifest.model_validate_json)
            ),
        )
        for method, path, manifest in zip(methods, slots, manifests, strict=True)
    }
