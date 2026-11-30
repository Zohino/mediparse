"""Otisky a zdroje vstupních souborů doladění."""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest

from mediparse.domain.inputs import InvalidInputError
from mediparse.infrastructure.file_digest import FileArtifact, LoadedFile
from mediparse.infrastructure.input_corpus_rule import load_input_corpus_rule
from mediparse.infrastructure.stage_inputs import RefinementFiles
from tests.stage_entrypoint_support import refinement_paths

if TYPE_CHECKING:
    from pathlib import Path


def test_refinement_files_preserve_digest_and_source(tmp_path: Path) -> None:
    """Každý vstup nese otisk vlastních bajtů a vlastní cestu."""
    paths = refinement_paths(tmp_path)
    inputs = RefinementFiles(
        config=paths.config,
        refinement=paths.refinement,
        matrix=paths.matrix,
        stage_results=paths.stage_results,
        stage_manifest=paths.stage_manifest,
    ).read()
    for loaded, path in (
        (inputs.stage, paths.config),
        (inputs.refinement, paths.refinement),
        (inputs.matrix, paths.matrix),
        (inputs.screening, paths.stage_results),
        (inputs.screening_manifest, paths.stage_manifest),
    ):
        assert loaded.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
        assert loaded.source == str(path)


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
