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
    """Spustí úlohu s náhradou pixi.

    Returns:
        Skutečné argumenty předané příkazu pixi.
    """
    return run_job_script(
        REPOSITORY / "scripts/metacentrum-experiment-job.sh",
        tmp_path / "job",
    )


def test_job_runs_snakemake_in_default_env(job_arguments: list[str]) -> None:
    """Úloha používá výchozí prostředí, rezervace CPU a čtyři cíle klasiky."""
    assert job_arguments[:3] == ["run", "--frozen", "snakemake"]
    arguments = " ".join(job_arguments[3:])
    for expected in (
        "--config mode=mimic",
        "--cores 40",
        "--resources mem_mb=240000",
        "--rerun-incomplete",
        "--keep-going",
        "results/experiment/en-classical/metrics.parquet",
        "results/experiment/en-classical-strip/metrics.parquet",
        "results/experiment/en-classical-nonorm/metrics.parquet",
        "results/experiment/en-classical-novariants/metrics.parquet",
    ):
        assert expected in arguments


def test_job_plans_only_training(tmp_path: Path, job_arguments: list[str]) -> None:
    """Nahrané vstupy plánují jen 20 tréninků a čtyři evaluace klasiky."""
    planning = tmp_path / "plan"
    resources = planning / "resources/mimic"
    resources.mkdir(parents=True)
    for name in ("cohort", "splits", "lemmas-en"):
        (resources / f"{name}.parquet").touch()
    jobs = planned_jobs(planning, job_arguments[3:])
    assert Counter(job["rule"] for job in jobs) == {
        "train_model": 20,
        "evaluate_model": 4,
    }


def test_job_refuses_missing_upload(tmp_path: Path, job_arguments: list[str]) -> None:
    """Chybějící kohorta skončí chybou vstupu bez stahování."""
    planning = tmp_path / "plan"
    resources = planning / "resources/mimic"
    resources.mkdir(parents=True)
    for name in ("splits", "lemmas-en"):
        (resources / f"{name}.parquet").touch()
    result = dry_run(planning, job_arguments[3:])
    assert result.returncode != 0
    assert "Missing input files" in result.stdout + result.stderr


def test_job_requests_cpu_resources() -> None:
    """PBS požaduje přesnou rezervaci CPU bez GPU a denní limit."""
    lines = (
        (REPOSITORY / "scripts/metacentrum-experiment-job.sh")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    assert [line for line in lines if line.startswith("#PBS -l select=")] == [
        "#PBS -l select=1:ncpus=40:mem=256gb:scratch_ssd=100gb"
    ]
    assert "#PBS -l walltime=24:00:00" in lines
