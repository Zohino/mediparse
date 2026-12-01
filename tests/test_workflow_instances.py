"""Pevné kořeny zápisu reálné a syntetické instance pipeline."""

from __future__ import annotations

import re
import subprocess
from typing import TYPE_CHECKING

import pytest

from tests.support import REPOSITORY

if TYPE_CHECKING:
    from pathlib import Path


def _planned_paths(tmp_path: Path, targets: list[str]) -> dict[str, set[str]]:
    """Spustí dry-run v prázdném adresáři.

    Returns:
        Výstupy, logy a benchmarky podle jmen pravidel.
    """
    for relative in ("workflow", "config", "resources/synthetic", "results/mimic"):
        link = tmp_path / relative
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(REPOSITORY / relative, target_is_directory=True)
    result = subprocess.run(
        ["snakemake", "--dry-run", *targets],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert result.returncode == 0, result.stderr + result.stdout
    jobs: dict[str, set[str]] = {}
    paths: set[str] = set()
    for line in result.stdout.splitlines():
        if match := re.fullmatch(r"(?:localrule|rule) (\w+):", line):
            paths = jobs.setdefault(match[1], set())
        elif match := re.fullmatch(r"    (?:output|log|benchmark): (.+)", line):
            paths.update(match[1].split(", "))
    return jobs


@pytest.mark.parametrize("targets", [["--forceall", "smoketest"], ["--forceall"]])
def test_synthetic_instance_writes_only_its_paths(
    tmp_path: Path, targets: list[str]
) -> None:
    """Syntetika zapisuje přesnou množinu artefaktů pod svými kořeny."""
    jobs = _planned_paths(tmp_path, targets)

    assert set().union(*jobs.values()) == {
        "build/smoketest/parquet/synthetic.json",
        "build/smoketest/synthetic.json",
        "build/smoketest/parquet/discharge.parquet",
        "build/smoketest/parquet/diagnoses_icd.parquet",
        "build/smoketest/parquet/discharge.source.json",
        "build/smoketest/parquet/diagnoses_icd.source.json",
        "logs/smoketest/synthetic_mimic.log",
        "build/smoketest/cohort.parquet",
        "build/smoketest/cohort/manifest.json",
        "logs/smoketest/cohort/build_cohort.log",
        "build/smoketest/splits.parquet",
        "logs/smoketest/experiment/make_splits.log",
        "build/smoketest/model.skops",
        "build/smoketest/predictions.parquet",
        "build/smoketest/experiment/run_manifest.json",
        "build/smoketest/experiment/training_costs.json",
        "logs/smoketest/experiment/train_model.log",
        "build/smoketest/experiment/benchmarks/train_model.tsv",
        "build/smoketest/experiment/metrics.parquet",
        "build/smoketest/experiment/evaluation_manifest.json",
        "logs/smoketest/experiment/evaluate_model.log",
        "build/smoketest/inference.parquet",
        "build/smoketest/experiment/inference_costs.json",
        "logs/smoketest/experiment/infer_model.log",
        "build/smoketest/experiment/benchmarks/infer_model.tsv",
    }


def test_mimic_instance_keeps_todays_paths(tmp_path: Path) -> None:
    """MIMIC zachovává původní cesty a žádný job nezapisuje do syntetiky."""
    jobs = _planned_paths(
        tmp_path,
        ["results/experiment/metrics.parquet", "resources/mimic/inference.parquet"],
    )

    assert set().union(
        *(
            jobs[name]
            for name in (
                "build_cohort",
                "make_splits",
                "train_model",
                "evaluate_model",
                "infer_model",
            )
        )
    ) == {
        "resources/mimic/cohort.parquet",
        "results/cohort/manifest.json",
        "logs/cohort/build_cohort.log",
        "resources/mimic/splits.parquet",
        "logs/experiment/make_splits.log",
        "resources/mimic/model.skops",
        "resources/mimic/predictions.parquet",
        "results/experiment/run_manifest.json",
        "results/experiment/training_costs.json",
        "logs/experiment/train_model.log",
        "results/experiment/benchmarks/train_model.tsv",
        "results/experiment/metrics.parquet",
        "results/experiment/evaluation_manifest.json",
        "logs/experiment/evaluate_model.log",
        "resources/mimic/inference.parquet",
        "results/experiment/inference_costs.json",
        "logs/experiment/infer_model.log",
        "results/experiment/benchmarks/infer_model.tsv",
    }
    assert all(
        not path.startswith(("build/", "logs/smoketest/"))
        for path in set().union(*jobs.values())
    )
