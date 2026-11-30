"""Výchozí a přesměrovaný kořen korpusu přes skutečný příkaz."""

from __future__ import annotations

import shutil
from typing import TYPE_CHECKING

import pytest

from mediparse.entrypoints.exit_code import ExitCode
from mediparse.synthetic.entrypoints.corpus_consistency import run
from tests.support import REPOSITORY_CONFIG, REPOSITORY_CORPUS, REPOSITORY_PLANS

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize("override", [False, True])
def test_corpus_root_default_and_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, override: bool
) -> None:
    """Bez voleb se čte resources/synthetic, volba corpus kořen přesměruje."""
    monkeypatch.chdir(tmp_path)
    root = tmp_path / ("X" if override else "resources/synthetic")
    shutil.copytree(REPOSITORY_CORPUS, root)
    (tmp_path / "config").mkdir()
    shutil.copyfile(REPOSITORY_CONFIG, tmp_path / "config/synthetic_plan.json")
    shutil.copyfile(REPOSITORY_PLANS, root / "plans.jsonl")
    args = (
        ["--corpus", str(root), "--plans", str(root / "plans.jsonl")]
        if override
        else []
    )
    assert run(args) == ExitCode.OK
    next((root / "en").glob("*.txt")).unlink()
    assert run(args) == ExitCode.BLOCKED
