"""Argumenty a otisk sdíleného modelového korpusu nezávisle na nástroji."""

from __future__ import annotations

from pathlib import Path

import pytest

from mediparse.entrypoints import model_corpus
from mediparse.entrypoints.model_corpus_paths import ModelCorpusPaths


def test_corpus_paths_by_convention() -> None:
    """Kořen dat mění kohortu a split, konfigurace zůstávají v repu."""
    assert ModelCorpusPaths.by_convention(data=Path("D")) == ModelCorpusPaths(
        lemmas=Path("D") / "lemmas-en.parquet",
        cohort=Path("D/cohort.parquet"),
        split=Path("D/splits.parquet"),
        candidates=Path("config/diagnosis_candidates.json"),
        lexicon=Path("config/section_headers.json"),
    )


@pytest.mark.parametrize(
    "changed",
    ["config", "split", "candidates", "lexicon", "dataset_sha256", "packages"],
)
def test_checkpoint_key_changes_with_each_input(tmp_path: Path, changed: str) -> None:
    """Každý vědecký vstup a verze knihoven jsou součástí klíče."""
    inputs = {
        name: tmp_path / name for name in ("config", "split", "candidates", "lexicon")
    }
    for path in inputs.values():
        path.write_bytes(b"synthetic")
    corpus = ModelCorpusPaths(
        lemmas=tmp_path / "lemmas-en.parquet",
        cohort=tmp_path / "cohort",
        split=inputs["split"],
        candidates=inputs["candidates"],
        lexicon=inputs["lexicon"],
    )
    packages = {"python": "test"}
    config = inputs["config"]
    before = model_corpus.checkpoint_key(config, corpus, "dataset", packages)
    assert model_corpus.checkpoint_key(config, corpus, "dataset", packages) == before
    dataset = "dataset"
    if changed == "dataset_sha256":
        dataset = "other"
    elif changed == "packages":
        packages = {"python": "other"}
    else:
        path = inputs[changed]
        path.write_bytes(path.read_bytes() + b" ")
    assert model_corpus.checkpoint_key(config, corpus, dataset, packages) != before
