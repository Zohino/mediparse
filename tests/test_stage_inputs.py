"""Otisky a zdroje vstupních souborů doladění."""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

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
