"""Úloha PBS spouští pouze připravenou tréninkovou a evaluační část DAG."""

from __future__ import annotations

import re
import subprocess
from collections import Counter
from typing import TYPE_CHECKING

import pytest

from tests import test_workflow_instances
from tests.support import REPOSITORY

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def job_arguments(tmp_path: Path) -> list[str]:
    """Spustí úlohu s náhradami pixi a GPU diagnostiky.

    Returns:
        Skutečné argumenty předané příkazu pixi.
    """
    workspace = tmp_path / "job"
    binaries = workspace / "bin"
    binaries.mkdir(parents=True)
    (workspace / "repo").symlink_to(REPOSITORY, target_is_directory=True)
    for name, body in {
        "pixi": 'printf "%s\\n" "$@" >"$PIXI_LOG"',
        "nvidia-smi": "exit 0",
        "git": "echo synthetic-revision",
        "time": 'touch "$TIME_LOG"; shift 3; exec "$@"',
    }.items():
        path = binaries / name
        path.write_text(f"#!/bin/bash\n{body}\n", encoding="utf-8")
        path.chmod(0o755)
    log = workspace / "pixi.log"
    result = subprocess.run(
        ["bash", str(REPOSITORY / "scripts/metacentrum-experiment-job.sh")],
        env={
            "PATH": "/usr/bin:/bin",
            "PBS_O_WORKDIR": str(workspace),
            "SCRATCHDIR": str(workspace / "scratch"),
            "PIXI_LOG": str(log),
            "TIME_LOG": str(workspace / "time.log"),
        },
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert (workspace / "time.log").is_file()
    return log.read_text(encoding="utf-8").splitlines()


def test_job_runs_snakemake_in_gpu_env(job_arguments: list[str]) -> None:
    """Úloha používá GPU prostředí, rezervace uzlu a výstup bez inference."""
    assert job_arguments[:5] == ["run", "--frozen", "-e", "gpu", "snakemake"]
    arguments = " ".join(job_arguments[5:])
    for expected in (
        "--config mode=mimic",
        "--cores 40",
        "--resources gpu=1 mem_mb=240000",
        "--rerun-incomplete",
        "--keep-going",
        "results/experiment/runs.parquet",
    ):
        assert expected in arguments


@pytest.mark.parametrize("missing_cohort", [False, True])
def test_job_plans_only_training(
    tmp_path: Path, job_arguments: list[str], *, missing_cohort: bool
) -> None:
    """Nahrané vstupy plánují 37 jobů; chybějící kohorta skončí bez stahování."""
    planning = tmp_path / "plan"
    resources = planning / "resources/mimic"
    resources.mkdir(parents=True)
    for name in ("cohort", "splits", "lemmas-en"):
        if name != "cohort" or not missing_cohort:
            (resources / f"{name}.parquet").touch()
    args = job_arguments[5:].copy()
    index = args.index("--cores")
    del args[index : index + 2]
    index = args.index("--resources")
    del args[index : index + 3]
    result = test_workflow_instances._dry_run(planning, args)
    output = result.stdout + result.stderr
    if missing_cohort:
        assert result.returncode != 0
        assert "Missing input files" in output
    else:
        assert result.returncode == 0, output
        rules = re.findall(r"^(?:localrule|rule) (\w+):", output, re.MULTILINE)
        assert Counter(rules) == {
            "train_model": 30,
            "evaluate_model": 6,
            "run_table": 1,
        }


def test_job_requests_compatible_gpu() -> None:
    """PBS požadavek připíná architekturu kompatibilní s prostředím GPU."""
    lines = (
        (REPOSITORY / "scripts/metacentrum-experiment-job.sh")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    assert (
        "#PBS -l select=1:ncpus=40:mem=256gb:ngpus=1:gpu_mem=16gb:"
        "gpu_cap=compute_80:scratch_ssd=100gb"
    ) in lines
