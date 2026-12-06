"""Instalace modelu z lokálního archivu s ověřením obsahu."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

from mediparse.domain.inputs import InvalidInputError

if TYPE_CHECKING:
    from pathlib import Path

    from mediparse.infrastructure.morphodita_model import MorphoditaModel


def test_install_extracts_verified_member(
    morphodita_model: MorphoditaModel, tmp_path: Path
) -> None:
    """Ověřený model se nainstaluje a další běh už archiv nepotřebuje."""
    target = tmp_path / "resources" / "morphodita" / "x.tagger"
    assert morphodita_model.install(target) is True
    assert target.read_bytes() == b"model"
    (tmp_path / "model.zip").unlink()
    assert morphodita_model.install(target) is False


@pytest.mark.parametrize(
    ("member", "match"),
    [("m/x.tagger", "SHA-256"), ("missing.tagger", "missing.tagger")],
)
def test_install_rejects_invalid_archive(
    morphodita_model: MorphoditaModel, tmp_path: Path, member: str, match: str
) -> None:
    """Nesprávný otisk ani chybějící člen nezanechá cílový soubor."""
    target = tmp_path / "resources" / "morphodita" / "x.tagger"
    invalid = replace(morphodita_model, member=member, sha256="0" * 64)
    with pytest.raises(InvalidInputError, match=match):
        invalid.install(target)
    assert list(target.parent.iterdir()) == []
