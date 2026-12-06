"""Doménové odmítnutí instalace se projeví návratovým kódem nástroje."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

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
        "CZECH_TAGGER",
        replace(morphodita_model, sha256="0" * 64),
    )
    assert entrypoint.run(tmp_path / "x.tagger") == ExitCode.REFUSED
