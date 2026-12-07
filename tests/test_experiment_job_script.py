"""Úloha PBS spouští pouze připravenou tréninkovou a evaluační část DAG."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

import pytest

from tests.job_script_support import run_job_script
from tests.support import REPOSITORY
from tests.workflow_support import dry_run, planned_jobs

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def job_arguments(tmp_path: Path) -> list[str]:
    """Spustí úlohu s náhradami pixi a GPU diagnostiky.

    Returns:
        Skutečné argumenty předané příkazu pixi.
    """
    return run_job_script(
        REPOSITORY / "scripts/metacentrum-experiment-job.sh",
        tmp_path / "job",
        {
            "pixi": 'printf "%s\\n" "$@" >"$PIXI_LOG"',
            "nvidia-smi": "exit 0",
            "git": "echo synthetic-revision",
            "time": 'touch "$TIME_LOG"; shift 3; exec "$@"',
        },
    )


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


def test_job_plans_only_training(tmp_path: Path, job_arguments: list[str]) -> None:
    """Nahrané vstupy plánují přesně trénink, evaluaci a tabulku běhů."""
    planning = tmp_path / "plan"
    resources = planning / "resources/mimic"
    resources.mkdir(parents=True)
    for name in ("cohort", "splits", "lemmas-en"):
        (resources / f"{name}.parquet").touch()
    jobs = planned_jobs(planning, job_arguments[5:])
    assert Counter(job["rule"] for job in jobs) == {
        "train_model": 30,
        "evaluate_model": 6,
        "run_table": 1,
    }


def test_job_refuses_missing_upload(tmp_path: Path, job_arguments: list[str]) -> None:
    """Chybějící kohorta skončí chybou vstupu bez stahování."""
    planning = tmp_path / "plan"
    resources = planning / "resources/mimic"
    resources.mkdir(parents=True)
    for name in ("splits", "lemmas-en"):
        (resources / f"{name}.parquet").touch()
    result = dry_run(planning, job_arguments[5:])
    assert result.returncode != 0
    assert "Missing input files" in result.stdout + result.stderr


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
