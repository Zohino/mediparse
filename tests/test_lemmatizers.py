"""Dostupnost a integrita nainstalovaných lemmatizátorů."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.language import Language
from mediparse.infrastructure.lemmatizers import InstalledLemmatizers
from mediparse.infrastructure.morphodita_model import CZECH_TAGGER

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize("present", [False, True])
def test_czech_tagger_requires_installation(tmp_path: Path, *, present: bool) -> None:
    """Chybějící i poškozený tagger uvede cestu a instalační příkaz."""
    path = tmp_path / CZECH_TAGGER.path
    if present:
        path.parent.mkdir(parents=True)
        path.write_bytes(b"incorrect tagger")
    with pytest.raises(InvalidInputError, match="mediparse-morphodita-model") as error:
        InstalledLemmatizers(tmp_path).prepare(Language.CS)
    assert str(path) in str(error.value)
