"""Sdílené dry-runy workflow a čtení naplánovaných jobů."""

from __future__ import annotations

import re
import subprocess
from typing import TYPE_CHECKING

from tests.support import REPOSITORY

if TYPE_CHECKING:
    from pathlib import Path


def dry_run(
    tmp_path: Path, targets: list[str], mode: str | None = None
) -> subprocess.CompletedProcess[str]:
    """Spustí dry-run v prázdném adresáři.

    Returns:
        Výsledek procesu včetně výstupů a návratového kódu.
    """
    for relative in (
        "workflow",
        "config",
        "resources/synthetic",
        "resources/icd",
        "resources/morphodita",
        "results/mimic",
        "results/refinement",
        "results/screening",
    ):
        link = tmp_path / relative
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.exists():
            link.symlink_to(REPOSITORY / relative, target_is_directory=True)
    return subprocess.run(
        [
            "snakemake",
            "--dry-run",
            *targets,
            *(["--config", f"mode={mode}"] if mode else []),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


def planned_jobs(
    tmp_path: Path, args: list[str], mode: str | None = None
) -> list[dict[str, object]]:
    """Přečte cesty, nároky a wildcardy jobů z dry-runu.

    Returns:
        Pravidlo, vstupy, výstupy, logy, benchmarky, wildcardy, vlákna a zdroje jobů.
    """
    result = dry_run(tmp_path, args, mode)
    assert result.returncode == 0, result.stderr + result.stdout
    jobs: list[dict[str, object]] = []
    for line in result.stdout.splitlines():
        if match := re.fullmatch(r"(?:localrule|rule) (\w+):", line):
            jobs.append({"rule": match[1], "threads": 1})
        elif match := re.fullmatch(r"    (input|output|log|benchmark): (.+)", line):
            jobs[-1][match[1]] = match[2].split(", ")
        elif match := re.fullmatch(r"    threads: (\d+)", line):
            jobs[-1]["threads"] = int(match[1])
        elif match := re.fullmatch(r"    (?:wildcards|resources): (.+)", line):
            for pair in match[1].split(", "):
                key, value = pair.split("=", 1)
                jobs[-1][key] = int(value) if value.isdecimal() else value
    return jobs
