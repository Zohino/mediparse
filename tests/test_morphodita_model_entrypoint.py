"""Doménové odmítnutí instalace se projeví návratovým kódem nástroje."""

from __future__ import annotations

from typing import TYPE_CHECKING
from zipfile import ZipFile

from mediparse.entrypoints import morphodita_model
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.infrastructure.morphodita_model import MorphoditaModel

if TYPE_CHECKING:
    from pathlib import Path

    import pytest


def test_run_refuses_checksum_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Chybný otisk zastaví nástroj s kódem REFUSED."""
    archive = tmp_path / "model.zip"
    with ZipFile(archive, "w") as stream:
        stream.writestr("m/x.tagger", b"model")
    monkeypatch.setattr(
        morphodita_model,
        "CZECH_TAGGER",
        MorphoditaModel(archive.as_uri(), "m/x.tagger", "0" * 64),
    )
    assert morphodita_model.run(tmp_path / "x.tagger") == ExitCode.REFUSED
