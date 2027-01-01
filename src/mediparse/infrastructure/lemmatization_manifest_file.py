"""Načtení manifestu lemmatizované kohorty."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mediparse.domain.lemmatization import LemmatizationManifest
from mediparse.infrastructure.input_file import parse_file

if TYPE_CHECKING:
    from pathlib import Path


def load_lemmatization_manifest(path: Path) -> LemmatizationManifest:
    """Přečte a přísně validuje manifest lemmatizace.

    Returns:
        Ověřený manifest lemmatizace.
    """
    return parse_file(path, LemmatizationManifest.model_validate_json)
