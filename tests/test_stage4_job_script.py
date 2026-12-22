"""Úloha předkola transformerů používá jednu GPU a hlásí její stav."""

from __future__ import annotations

from time import monotonic
from typing import TYPE_CHECKING

import pytest

from tests.job_script_support import run_job_script
from tests.support import REPOSITORY

if TYPE_CHECKING:
    from pathlib import Path

SCRIPT = REPOSITORY / "scripts/metacentrum-stage4-job.sh"
STAGE4_STUBS = {
    "sleep": "exit 0",
    "curl": 'printf "%s\\n" "$@" >>"$PBS_O_WORKDIR/curl.log"',
}


@pytest.fixture
def job_workspace(tmp_path: Path) -> Path:
    """Připraví syntetické téma pro testovací náhradu notifikací.

    Returns:
        Pracovní adresář úlohy s tématem pro notifikace.
    """
    (tmp_path / "ntfy-topic").write_text("synthetic-topic", encoding="utf-8")
    return tmp_path


@pytest.fixture
def gpu_query() -> str:
    """Vrátí tělo syntetického dotazu na dvě různě vytížené GPU.

    Returns:
        Bashový příkaz se dvěma řádky diagnostiky.
    """
    return 'printf "%s\\n" "0, GPU-a, 40000, 97" "1, GPU-b, 512, 0"'


@pytest.fixture
def job_arguments(job_workspace: Path, gpu_query: str) -> list[str]:
    """Spustí předkolo nad syntetickou diagnostikou bez GPU a sítě.

    Returns:
        Argumenty předané příkazu pixi.
    """
    return run_job_script(
        SCRIPT,
        job_workspace,
        {
            **STAGE4_STUBS,
            "nvidia-smi": (f'if [[ "$*" == *--query-gpu=* ]]; then\n{gpu_query}\nfi'),
        },
    )


def test_job_runs_transformer_tuning(job_arguments: list[str]) -> None:
    """Předkolo používá aktuální CLI a konvenční cesty."""
    assert job_arguments == [
        "run",
        "--frozen",
        "-e",
        "gpu",
        "mediparse-stage-tuning",
        "transformers",
    ]


def test_job_requests_one_gpu() -> None:
    """PBS rezervuje jednu GPU s nejméně 40 GB paměti na nejvýše čtrnáct dní."""
    lines = SCRIPT.read_text(encoding="utf-8").splitlines()
    assert (
        "#PBS -l select=1:ncpus=2:mem=32gb:ngpus=1:gpu_mem=40gb:gpu_cap=compute_80:scratch_ssd=100gb"
    ) in lines
    assert "#PBS -l walltime=336:00:00" in lines


@pytest.mark.usefixtures("job_arguments")
def test_job_records_gpu_check(tmp_path: Path) -> None:
    """Jen GPU s více než 2048 MiB se započte do notifikace."""
    assert (tmp_path / "logs/stage4-gpus.csv").read_text(
        encoding="utf-8"
    ).splitlines() == ["0, GPU-a, 40000, 97", "1, GPU-b, 512, 0"]
    notifications = (tmp_path / "curl.log").read_text(encoding="utf-8")
    assert "GPU s obsazenou pamětí: 1/2" in notifications
    assert "https://ntfy.sh/synthetic-topic" in notifications


@pytest.mark.parametrize(
    ("gpu_query", "occupied"),
    [('echo "0, GPU-a, 40000, 97"', "1/1"), ("exit 1", "0/0")],
)
@pytest.mark.usefixtures("job_arguments")
def test_job_reports_detected_gpu_count(tmp_path: Path, occupied: str) -> None:
    """Jmenovatel notifikace odpovídá počtu skutečně zjištěných GPU."""
    assert f"GPU s obsazenou pamětí: {occupied}" in (tmp_path / "curl.log").read_text(
        encoding="utf-8"
    )


def test_job_stops_monitor_when_tuning_fails(job_workspace: Path) -> None:
    """Pád ladění ukončí čekající monitor bez zavádějící zprávy o GPU."""
    started = monotonic()
    run_job_script(
        SCRIPT,
        job_workspace,
        {**STAGE4_STUBS, "pixi": "exit 1", "sleep": "exec /usr/bin/sleep 30"},
        expected_returncode=1,
    )
    assert monotonic() - started < 10
    assert "GPU s obsazenou pamětí" not in (job_workspace / "curl.log").read_text(
        encoding="utf-8"
    )
