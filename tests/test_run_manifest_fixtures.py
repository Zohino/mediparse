"""Kontrakt JSON manifestů: pevná syntetická provenance zapsaná producentem Pythonu."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from mediparse.domain.run_manifest import EvaluationManifest, RunManifest
from mediparse.infrastructure.json_file import write_model
from tests.manifest_support import CONTRACTS, evaluation_manifest, training_manifest

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize("name", ["run_manifest.json", "evaluation_manifest.json"])
def test_shared_manifest_fixture_matches_writer_and_lineage(
    tmp_path: Path, name: str
) -> None:
    """Fixture projde přísným modelem, odpovídá zapisovači a váže správné vstupy.

    Přegenerování: write_model(CONTRACTS / "run_manifest.json", training_manifest(row_id="smoketest"))
    a potom write_model(CONTRACTS / "evaluation_manifest.json", evaluation_manifest()).
    """
    expected = (
        training_manifest(row_id="smoketest")
        if name == "run_manifest.json"
        else evaluation_manifest()
    )
    model = RunManifest if name == "run_manifest.json" else EvaluationManifest
    fixture = (CONTRACTS / name).read_bytes()
    assert model.model_validate_json(fixture) == expected
    output = tmp_path / name
    write_model(output, expected)
    assert output.read_bytes() == fixture
