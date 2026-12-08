"""Spouštění úloh PBS nad syntetickým prostředím a náhradami nástrojů."""

from __future__ import annotations

import subprocess
from typing import TYPE_CHECKING

from tests.support import REPOSITORY

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path


JOB_STUBS = {
    "pixi": 'printf "%s\\n" "$@" >"$PIXI_LOG"',
    "git": "echo synthetic-revision",
    "time": 'touch "$TIME_LOG"; shift 3; exec "$@"',
    "nvidia-smi": "exit 0",
}


def install_stubs(binaries: Path, stubs: Mapping[str, str]) -> None:
    """Zapíše spustitelné bashové náhrady nástrojů do adresáře."""
    binaries.mkdir(parents=True)
    for name, body in stubs.items():
        path = binaries / name
        path.write_text(f"#!/bin/bash\n{body}\n", encoding="utf-8")
        path.chmod(0o755)


def run_job_script(
    script: Path,
    workspace: Path,
    stubs: Mapping[str, str] | None = None,
    *,
    expected_returncode: int = 0,
) -> list[str]:
    """Spustí úlohu bez GPU a sítě a ověří očekávaný návratový kód.

    Args:
        script: Cesta ke skriptu úlohy.
        workspace: Pracovní adresář syntetické úlohy.
        stubs: Těla bashových náhrad podle názvu nástroje.
        expected_returncode: Očekávaný návratový kód úlohy.

    Returns:
        Argumenty pixi při úspěchu, jinak prázdný seznam.
    """
    binaries = workspace / "bin"
    install_stubs(binaries, {**JOB_STUBS, **(stubs or {})})
    (workspace / "repo").symlink_to(REPOSITORY, target_is_directory=True)
    log = workspace / "pixi.log"
    result = subprocess.run(
        ["bash", str(script)],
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
    assert result.returncode == expected_returncode, result.stderr
    # Úloha může selhat před spuštěním time nebo pixi, proto jejich logy vyžaduje jen úspěch.
    if expected_returncode != 0:
        return []
    assert (workspace / "time.log").is_file()
    return log.read_text(encoding="utf-8").splitlines()
