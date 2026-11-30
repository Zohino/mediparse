"""Otisk bajtů souboru a srozumitelné odmítnutí chyb čtení."""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest

from mediparse.domain.inputs import InvalidInputError
from mediparse.infrastructure.file_digest import FileArtifact, LoadedFile, file_sha256
from mediparse.infrastructure.input_corpus_rule import load_input_corpus_rule

if TYPE_CHECKING:
    from pathlib import Path


def test_missing_file_is_refused_with_path(tmp_path: Path) -> None:
    """Chybějící soubor má vlastní diagnostiku s cestou."""
    path = tmp_path / "missing.parquet"

    with pytest.raises(InvalidInputError) as error:
        file_sha256(path)

    assert str(error.value) == f"Soubor {path} neexistuje."


def test_directory_is_refused_as_unreadable_file(tmp_path: Path) -> None:
    """Adresář místo souboru skončí doménovou chybou čtení s cestou."""
    with pytest.raises(InvalidInputError) as error:
        file_sha256(tmp_path)

    assert str(error.value) == f"Soubor {tmp_path} nelze přečíst."


def test_digest_matches_known_sha256(tmp_path: Path) -> None:
    """Bajty abc mají známý SHA-256 podle coreutils sha256sum."""
    path = tmp_path / "output.parquet"
    path.write_bytes(b"abc")

    assert (
        file_sha256(path)
        == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )


def test_loaded_file_and_artifact_preserve_bytes(tmp_path: Path) -> None:
    """Načtená hodnota i artefakt odkazují na skutečné bajty stejného souboru."""
    path = tmp_path / "value.json"
    path.write_text('{"min_chars": 100}', encoding="utf-8")
    loaded = LoadedFile(path, load_input_corpus_rule).read()
    artifact = FileArtifact(path)

    assert loaded.value.min_chars == 100
    assert (
        loaded.sha256
        == artifact.sha256()
        == hashlib.sha256(path.read_bytes()).hexdigest()
    )
    assert loaded.source == artifact.source == str(path)


def test_loaded_file_reports_loader_error_before_digest(tmp_path: Path) -> None:
    """Chybějící vstup zachová doménovou hlášku loaderu před výpočtem otisku."""
    path = tmp_path / "missing.json"
    with pytest.raises(InvalidInputError, match="Chybí vstup loaderu"):
        LoadedFile(
            path, Mock(side_effect=InvalidInputError("Chybí vstup loaderu"))
        ).read()
