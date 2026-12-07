"""Ověření společného nastavení překladu v úlohách PBS."""

from __future__ import annotations

import shutil
import subprocess
from textwrap import dedent
from typing import TYPE_CHECKING

import pytest

from tests.support import REPOSITORY

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def job_workspace(tmp_path: Path) -> Path:
    """Připraví kopii úloh a náhrady nástrojů bez GPU a sítě.

    Returns:
        Pracovní adresář se syntetickým prostředím úloh.
    """
    workspace = tmp_path / "w"
    translation = workspace / "repo/translation"
    translation.mkdir(parents=True)
    for script in ("job-env.sh", "translate-job.sh", "pilot-job.sh"):
        shutil.copyfile(REPOSITORY / "translation" / script, translation / script)
    scripts = workspace / "repo/scripts"
    scripts.mkdir()
    shutil.copyfile(
        REPOSITORY / "scripts/metacentrum-job-env.sh",
        scripts / "metacentrum-job-env.sh",
    )
    binaries = workspace / "bin"
    binaries.mkdir()
    commands = {
        "pixi": dedent("""
            if [[ " $* " == *" -c "* ]]; then
                cat >/dev/null
                echo "m r"
            else
                echo "$*" >>"$PIXI_LOG"
            fi
            """),
        "nvidia-smi": "\nexit 0\n",
        "findmnt": "\nexit 0\n",
    }
    for name, body in commands.items():
        executable = binaries / name
        executable.write_text("#!/bin/bash\n" + body, encoding="utf-8")
        executable.chmod(0o755)
    token = tmp_path / "mediparse-translation/.hf_token"
    token.parent.mkdir()
    token.write_text("synthetic-token", encoding="utf-8")
    return workspace


@pytest.mark.parametrize(
    ("script", "workdir", "shards", "extra_arguments"),
    [
        ("pilot-job.sh", "pilot/full", {}, ""),
        (
            "translate-job.sh",
            "cohort",
            {"SHARD": "0", "SHARDS": "2"},
            " --shard 0 --shards 2",
        ),
    ],
    ids=["pilot", "cohort"],
)
def test_job_translates_with_cohort_settings(
    job_workspace: Path,
    script: str,
    workdir: str,
    shards: dict[str, str],
    extra_arguments: str,
) -> None:
    """Úloha stáhne váhy a jednou přeloží plán s volbami plného běhu."""
    repo = job_workspace / "repo"
    plan_directory = repo / "resources/mimic/translation" / workdir
    plan_directory.mkdir(parents=True)
    (plan_directory / "requests.jsonl").write_text(
        '{"model":"m","revision":"r"}\n', encoding="utf-8"
    )
    log = job_workspace / "pixi.log"
    result = subprocess.run(
        ["bash", str(repo / "translation" / script)],
        env={
            "PATH": "/usr/bin:/bin",
            "PBS_O_WORKDIR": str(job_workspace),
            "SCRATCHDIR": str(job_workspace / "scratch"),
            "PIXI_LOG": str(log),
            **shards,
        },
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
    )

    assert result.returncode == 0, result.stderr
    assert log.read_text(encoding="utf-8").splitlines() == [
        (
            f"run --manifest-path {repo}/pyproject.toml --frozen -e translate "
            "hf download m --revision r"
        ),
        (
            f"run --manifest-path {repo}/pyproject.toml --frozen -e translate "
            f"python {repo}/translation/translate.py --workdir {plan_directory}"
            f"{extra_arguments} --batch 256 --fill continuous"
        ),
    ]
