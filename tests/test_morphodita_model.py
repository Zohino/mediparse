"""Instalace modelu z lokálního archivu s ověřením obsahu."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from mediparse.domain.inputs import InvalidInputError
from mediparse.infrastructure.morphodita_model import MorphoditaModel

if TYPE_CHECKING:
    from pathlib import Path


def test_install_extracts_verified_member(
    morphodita_model: MorphoditaModel, tmp_path: Path
) -> None:
    """Ověřený model se nainstaluje a další běh už archiv nepotřebuje."""
    target = tmp_path / "installed" / "x.tagger"
    assert morphodita_model.install(target) is True
    assert target.read_bytes() == b"model"
    (tmp_path / "model.zip").unlink()
    assert morphodita_model.install(target) is False


@pytest.mark.parametrize("member", ["m/x.tagger", "missing.tagger"])
def test_install_rejects_checksum_mismatch(
    morphodita_model: MorphoditaModel, tmp_path: Path, member: str
) -> None:
    """Nesprávný otisk ani chybějící člen nezanechá cílový soubor."""
    target = tmp_path / "installed" / "x.tagger"
    invalid = MorphoditaModel(morphodita_model.url, member, "0" * 64)
    with pytest.raises(InvalidInputError):
        invalid.install(target)
    assert not target.exists()
    assert list(target.parent.iterdir()) == []
