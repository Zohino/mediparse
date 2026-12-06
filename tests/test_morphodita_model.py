"""Instalace modelu z lokálního archivu s ověřením obsahu."""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING
from zipfile import ZipFile

import pytest

from mediparse.domain.inputs import InvalidInputError
from mediparse.infrastructure.morphodita_model import MorphoditaModel

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def model(tmp_path: Path) -> MorphoditaModel:
    """Připraví archiv se známým obsahem bez sítě.

    Returns:
        Model s URL lokálního ZIPu a správným otiskem.
    """
    archive = tmp_path / "model.zip"
    with ZipFile(archive, "w") as stream:
        stream.writestr("m/x.tagger", b"model")
    return MorphoditaModel(
        archive.as_uri(), "m/x.tagger", hashlib.sha256(b"model").hexdigest()
    )


def test_install_extracts_verified_member(
    model: MorphoditaModel, tmp_path: Path
) -> None:
    """Ověřený model se nainstaluje a další běh už archiv nepotřebuje."""
    target = tmp_path / "installed" / "x.tagger"
    assert model.install(target) is True
    assert target.read_bytes() == b"model"
    (tmp_path / "model.zip").unlink()
    assert model.install(target) is False


@pytest.mark.parametrize("member", ["m/x.tagger", "missing.tagger"])
def test_install_rejects_checksum_mismatch(
    model: MorphoditaModel, tmp_path: Path, member: str
) -> None:
    """Nesprávný otisk ani chybějící člen nezanechá cílový soubor."""
    target = tmp_path / "installed" / "x.tagger"
    invalid = MorphoditaModel(model.url, member, "0" * 64)
    with pytest.raises(InvalidInputError):
        invalid.install(target)
    assert not target.exists()
    assert list(target.parent.iterdir()) == []
