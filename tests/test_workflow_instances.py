"""Pevné kořeny zápisu režimů pipeline a ochrana jejich výběru."""

from __future__ import annotations

import re
import subprocess
from typing import TYPE_CHECKING

import pytest

from mediparse.synthetic.infrastructure.synthetic_tables import SYNTHETIC_MIMIC_TABLES
from tests.support import REPOSITORY

if TYPE_CHECKING:
    from pathlib import Path


def _dry_run(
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
        "resources/morphodita",
        "results/mimic",
    ):
        link = tmp_path / relative
        link.parent.mkdir(parents=True, exist_ok=True)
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


def _planned_paths(
    tmp_path: Path, targets: list[str], mode: str | None = None
) -> dict[str, set[str]]:
    """Získá naplánované cesty úspěšného dry-runu.

    Returns:
        Výstupy, logy a benchmarky podle jmen pravidel.
    """
    result = _dry_run(tmp_path, targets, mode)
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
def test_synthetic_mode_writes_only_its_paths(
    tmp_path: Path, targets: list[str]
) -> None:
    """Syntetika zapisuje přesnou množinu artefaktů pod svými kořeny."""
    jobs = _planned_paths(tmp_path, targets)

    assert set(jobs) == {
        "synthetic_mimic",
        "synthetic_czech_cohort",
        "build_cohort",
        "make_splits",
        "lemmatize_shard",
        "gather_lemmas",
        "train_model",
        "evaluate_model",
        "infer_model",
        "smoketest",
    }

    lemma_paths: set[str] = set()
    for language in ("en", "cs"):
        lemma_paths.update({
            f"build/smoketest/lemmas-{language}.parquet",
            f"build/smoketest/lemmatization/{language}.json",
            f"logs/smoketest/lemmatization/{language}.log",
            *(
                f"build/smoketest/lemmas-{language}-{i}-of-20.parquet"
                for i in range(1, 21)
            ),
            *(
                f"logs/smoketest/lemmatization/{language}-{i}-of-20.log"
                for i in range(1, 21)
            ),
            *(
                f"build/smoketest/lemmatization/benchmarks/{language}-{i}-of-20.tsv"
                for i in range(1, 21)
            ),
        })
    assert set().union(*jobs.values()) == lemma_paths | {
        "build/smoketest/cohort-cs.parquet",
        "logs/smoketest/synthetic_czech_cohort.log",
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


def test_mimic_mode_keeps_todays_paths(tmp_path: Path) -> None:
    """MIMIC zachovává původní cesty a žádný job nezapisuje do syntetiky."""
    jobs = _planned_paths(
        tmp_path,
        ["results/experiment/metrics.parquet", "resources/mimic/inference.parquet"],
        mode="mimic",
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


@pytest.mark.parametrize(
    ("setting", "message"),
    [
        ("mode=mimc", "Povolené režimy jsou synthetic a mimic."),
        ('pathvars={"resources":"x"}', "Kořeny cest určuje režim"),
    ],
)
def test_rejects_unknown_mode_and_path_override(
    tmp_path: Path, setting: str, message: str
) -> None:
    """Neznámý režim a volné kořeny cest skončí chybou při parsování."""
    result = _dry_run(tmp_path, ["smoketest", "--config", setting])

    assert result.returncode != 0
    assert message in result.stderr + result.stdout


def test_smoketest_absent_in_mimic_mode(tmp_path: Path) -> None:
    """Souhrn s ukázkou textu nesmí být dostupný nad reálnými daty."""
    result = _dry_run(tmp_path, ["smoketest"], mode="mimic")

    assert result.returncode != 0
    assert "MissingRuleException" in result.stderr + result.stdout


def test_eda_source_is_synthetic_mimic_output(tmp_path: Path) -> None:
    """Pevný zdroj EDA odpovídá výstupům pravidla syntetického MIMIC."""
    paths = _planned_paths(tmp_path, ["--forceall", "synthetic_mimic"])[
        "synthetic_mimic"
    ]
    assert {
        str(SYNTHETIC_MIMIC_TABLES / name)
        for name in ("discharge.parquet", "diagnoses_icd.parquet", "synthetic.json")
    } <= paths


def test_lemma_target_scatters_english_cohort(tmp_path: Path) -> None:
    """Samostatný cíl lemmat naplánuje dvacet souvislých dílů a složení."""
    jobs = _planned_paths(tmp_path, ["build/smoketest/lemmas-en.parquet"])
    assert {"lemmatize_shard", "gather_lemmas"} <= jobs.keys()
    assert "build/smoketest/lemmatization/en.json" in jobs["gather_lemmas"]
    assert {
        f"build/smoketest/lemmas-en-{i}-of-20.parquet" for i in range(1, 21)
    } <= jobs["lemmatize_shard"]
