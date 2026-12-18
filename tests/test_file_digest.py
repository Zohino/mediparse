"""Otisk bajtů souboru a srozumitelné odmítnutí chyb čtení."""

from __future__ import annotations

import hashlib
import os
import re
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest

from mediparse.domain.inputs import InvalidInputError
from mediparse.infrastructure.file_digest import (
    DirectoryArtifact,
    FileArtifact,
    LoadedFile,
    directory_sha256,
    file_sha256,
)
from mediparse.infrastructure.input_corpus_rule import load_input_corpus_rule

if TYPE_CHECKING:
    from collections.abc import Callable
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


def test_directory_digest_is_sorted_sha256sum_listing(tmp_path: Path) -> None:
    """Ruční výpis zahrnuje seřazené relativní cesty včetně podadresáře."""
    (tmp_path / "b.txt").write_bytes(b"beta")
    (tmp_path / "a.txt").write_bytes(b"alfa")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub/c.txt").write_bytes(b"gama")
    listing = (
        f"{hashlib.sha256(b'alfa').hexdigest()}  a.txt\n"
        f"{hashlib.sha256(b'beta').hexdigest()}  b.txt\n"
        f"{hashlib.sha256(b'gama').hexdigest()}  sub/c.txt\n"
    )
    artifact = DirectoryArtifact(tmp_path)
    assert artifact.sha256() == hashlib.sha256(listing.encode()).hexdigest()
    assert artifact.source == str(tmp_path)


@pytest.mark.parametrize("change", ["content", "name"])
def test_directory_digest_changes_with_content_and_name(
    tmp_path: Path, change: str
) -> None:
    """Identitu mění přepsaný bajt i samotné přejmenování souboru."""
    path = tmp_path / "a.txt"
    path.write_bytes(b"alfa")
    before = directory_sha256(tmp_path)
    if change == "content":
        path.write_bytes(b"Alfa")
    else:
        path.rename(tmp_path / "b.txt")
    assert directory_sha256(tmp_path) != before


@pytest.mark.parametrize(
    "operation", [directory_sha256, lambda path: DirectoryArtifact(path).size_bytes()]
)
@pytest.mark.parametrize("missing", [False, True])
def test_missing_or_empty_directory_is_refused(
    tmp_path: Path, operation: Callable[[Path], object], *, missing: bool
) -> None:
    """Chybějící ani prázdný adresář není identita modelu."""
    with pytest.raises(
        InvalidInputError, match="neexistuje" if missing else "chybí nebo je prázdný"
    ):
        operation(tmp_path / "missing" if missing else tmp_path)


def test_unreadable_subdirectory_is_refused(tmp_path: Path) -> None:
    """Nečitelná část modelu nesmí zmizet z otisku jeho souborů."""
    if os.geteuid() == 0:
        pytest.skip("Root může číst i adresář bez oprávnění.")
    (tmp_path / "model.json").write_bytes(b"{}")
    locked = tmp_path / "locked"
    locked.mkdir()
    (locked / "weights").write_bytes(b"weights")
    locked.chmod(0)
    try:
        with pytest.raises(InvalidInputError, match="nelze přečíst"):
            directory_sha256(tmp_path)
    finally:
        locked.chmod(0o700)


def test_directory_size_sums_nested_files(tmp_path: Path) -> None:
    """Dva čtyřbajtové soubory a tři bajty v podadresáři dávají 11."""
    (tmp_path / "a").write_bytes(b"alfa")
    (tmp_path / "b").write_bytes(b"beta")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub/c").write_bytes(b"abc")
    assert DirectoryArtifact(tmp_path).size_bytes() == 11


def test_directory_size_translates_missing_file_with_directory_path(
    tmp_path: Path,
) -> None:
    """Chybějící cíl odkazu při stat se odmítne s cestou adresáře modelu."""
    (tmp_path / "model.json").symlink_to("missing")
    with pytest.raises(
        InvalidInputError, match=re.escape(f"Soubor {tmp_path} neexistuje")
    ):
        DirectoryArtifact(tmp_path).size_bytes()
