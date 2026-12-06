"""Doménové odmítnutí instalace se projeví návratovým kódem nástroje."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING
from zipfile import ZipFile

from mediparse.domain.language import Language
from mediparse.entrypoints import morphodita_model as entrypoint
from mediparse.entrypoints.exit_code import ExitCode

if TYPE_CHECKING:
    from pathlib import Path

    import pytest

    from mediparse.infrastructure.morphodita_model import MorphoditaModel


def test_run_refuses_checksum_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, morphodita_model: MorphoditaModel
) -> None:
    """Chybný otisk zastaví nástroj s kódem REFUSED."""
    monkeypatch.setattr(
        entrypoint,
        "MORPHODITA_MODELS",
        {Language.CS: replace(morphodita_model, sha256="0" * 64)},
    )
    assert entrypoint.run(tmp_path, archives={}) == ExitCode.REFUSED


def test_run_installs_from_local_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, morphodita_model: MorphoditaModel
) -> None:
    """Lokální archiv nahradí síťový zdroj a zachová ověření taggeru."""
    monkeypatch.setattr(
        entrypoint,
        "MORPHODITA_MODELS",
        {
            language: replace(
                morphodita_model,
                url="https://invalid.invalid/model.zip",
                member="m/x.tagger" if language is Language.CS else "en/english.tagger",
            )
            for language in Language
        },
    )

    english = tmp_path / "english.zip"
    with ZipFile(english, "w") as stream:
        stream.writestr("en/english.tagger", b"model")
    assert (
        entrypoint.run(
            tmp_path,
            archives={Language.CS: tmp_path / "model.zip", Language.EN: english},
        )
        == ExitCode.OK
    )
    assert (tmp_path / morphodita_model.path).read_bytes() == b"model"
    assert (tmp_path / "resources/morphodita/english.tagger").read_bytes() == b"model"
