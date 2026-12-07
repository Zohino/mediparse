"""Pevné kořeny zápisu režimů pipeline a ochrana jejich výběru."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

from mediparse.synthetic.infrastructure.synthetic_tables import SYNTHETIC_MIMIC_TABLES
from tests.support import MATRIX_ROWS, REPOSITORY


def _experiment_paths(resources: str, results: str, logs: str) -> set[str]:
    templates = (
        "{resources}/model-{row}-fold-{fold}",
        "{resources}/predictions-{row}-fold-{fold}.parquet",
        "{resources}/inference-{row}-fold-{fold}.parquet",
        "{results}/experiment/{row}/fold-{fold}/run_manifest.json",
        "{results}/experiment/{row}/fold-{fold}/training_costs.json",
        "{results}/experiment/{row}/fold-{fold}/inference_costs.json",
        "{results}/experiment/{row}/fold-{fold}/benchmarks/train_model.tsv",
        "{results}/experiment/{row}/fold-{fold}/benchmarks/infer_model.tsv",
        "{logs}/experiment/{row}/fold-{fold}/train_model.log",
        "{logs}/experiment/{row}/fold-{fold}/infer_model.log",
    )
    row_templates = (
        "{results}/experiment/{row}/metrics.parquet",
        "{results}/experiment/{row}/evaluation_manifest.json",
        "{results}/experiment/{row}/benchmarks/evaluate_model.tsv",
        "{logs}/experiment/{row}/evaluate_model.log",
    )
    return (
        {
            template.format(
                resources=resources, results=results, logs=logs, row=row, fold=fold
            )
            for row in MATRIX_ROWS
            for fold in range(5)
            for template in templates
        }
        | {
            template.format(results=results, logs=logs, row=row)
            for row in MATRIX_ROWS
            for template in row_templates
        }
        | {f"{results}/experiment/runs.parquet", f"{logs}/experiment/run_table.log"}
    )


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
        "results/refinement",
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


def _planned_jobs(
    tmp_path: Path, args: list[str], mode: str
) -> list[dict[str, object]]:
    """Přečte nároky a wildcardy jobů z dry-runu.

    Returns:
        Pravidlo, wildcardy, vlákna a zdroje každého jobu.
    """
    result = _dry_run(tmp_path, [*args, "--cores", "40"], mode)
    assert result.returncode == 0, result.stderr + result.stdout
    jobs: list[dict[str, object]] = []
    for line in result.stdout.splitlines():
        if match := re.fullmatch(r"(?:localrule|rule) (\w+):", line):
            jobs.append({"rule": match[1], "threads": 1})
        elif match := re.fullmatch(r"    threads: (\d+)", line):
            jobs[-1]["threads"] = int(match[1])
        elif match := re.fullmatch(r"    (?:wildcards|resources): (.+)", line):
            for pair in match[1].split(", "):
                key, value = pair.split("=", 1)
                jobs[-1][key] = int(value) if value.isdecimal() else value
    return jobs


def test_mimic_training_resources(tmp_path: Path) -> None:
    """Plán MIMIC rezervuje prostředky podle vítěze stupně."""
    jobs = _planned_jobs(tmp_path, ["experiment"], "mimic")
    training = [job for job in jobs if job["rule"] == "train_model"]
    evaluations = [job for job in jobs if job["rule"] == "evaluate_model"]
    assert len(evaluations) == 6
    assert all(job["mem_mb"] == 32000 for job in evaluations)
    assert len(training) == 30
    for job in training:
        row = str(job["row"])
        expected = (
            (16, 0, 40000)
            if row == "en-embeddings"
            else (1, 1, 48000)
            if row == "en-networks"
            else (1, 0, 96000)
        )
        assert (job["threads"], job["gpu"], job["mem_mb"]) == expected


def _planned_paths(
    tmp_path: Path, targets: list[str], mode: str | None = None
) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """Získá naplánované cesty úspěšného dry-runu.

    Returns:
        Výstupy, logy a benchmarky podle jmen pravidel.
    """
    result = _dry_run(tmp_path, targets, mode)
    assert result.returncode == 0, result.stderr + result.stdout
    jobs: dict[str, set[str]] = {}
    inputs: dict[str, set[str]] = {}
    paths: set[str] = set()
    rule = ""
    for line in result.stdout.splitlines():
        if match := re.fullmatch(r"(?:localrule|rule) (\w+):", line):
            rule = match[1]
            paths = jobs.setdefault(rule, set())
        elif match := re.fullmatch(r"    (?:output|log|benchmark): (.+)", line):
            paths.update(match[1].split(", "))
        elif match := re.fullmatch(r"    input: (.+)", line):
            inputs.setdefault(rule, set()).update(match[1].split(", "))
    return jobs, inputs


@pytest.mark.parametrize("targets", [["--forceall", "smoketest"], ["--forceall"]])
def test_synthetic_mode_writes_only_its_paths(
    tmp_path: Path, targets: list[str]
) -> None:
    """Syntetika zapisuje přesnou množinu artefaktů pod svými kořeny."""
    jobs, _ = _planned_paths(tmp_path, targets)

    assert set(jobs) == {
        "synthetic_mimic",
        "synthetic_czech_cohort",
        "build_cohort",
        "make_splits",
        "lemmatize_shard",
        "gather_lemmas",
        "train_model",
        "evaluate_model",
        "run_table",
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
    assert set().union(*jobs.values()) == lemma_paths | _experiment_paths(
        "build/smoketest", "build/smoketest", "logs/smoketest"
    ) | {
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
    }


def test_mimic_mode_writes_experiment_paths(tmp_path: Path) -> None:
    """MIMIC plánuje všech třicet běhů pod chráněnými a veřejnými kořeny."""
    jobs, _ = _planned_paths(tmp_path, ["download_mimic", "experiment"], mode="mimic")
    actual = set().union(
        *(
            jobs[name]
            for name in ("train_model", "evaluate_model", "infer_model", "run_table")
        )
    )
    assert actual == _experiment_paths("resources/mimic", "results", "logs")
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
    paths = _planned_paths(tmp_path, ["--forceall", "synthetic_mimic"])[0][
        "synthetic_mimic"
    ]
    assert {
        str(SYNTHETIC_MIMIC_TABLES / name)
        for name in ("discharge.parquet", "diagnoses_icd.parquet", "synthetic.json")
    } <= paths


def test_lemma_target_scatters_english_cohort(tmp_path: Path) -> None:
    """Samostatný cíl lemmat naplánuje dvacet souvislých dílů a složení."""
    jobs, _ = _planned_paths(tmp_path, ["build/smoketest/lemmas-en.parquet"])
    assert {"lemmatize_shard", "gather_lemmas"} <= jobs.keys()
    assert "build/smoketest/lemmatization/en.json" in jobs["gather_lemmas"]
    assert {
        f"build/smoketest/lemmas-en-{i}-of-20.parquet" for i in range(1, 21)
    } <= jobs["lemmatize_shard"]


@pytest.mark.parametrize(
    ("mode", "target", "settings"),
    [
        (
            "synthetic",
            "build/smoketest/experiment/en-networks/fold-3/run_manifest.json",
            "config/training_synthetic.json",
        ),
        (
            "mimic",
            "results/experiment/en-networks/fold-3/run_manifest.json",
            "config/training.json",
        ),
    ],
)
def test_train_model_reads_stage_of_row(
    tmp_path: Path, mode: str, target: str, settings: str
) -> None:
    """Vstupy jobu patří stupni řádku; matice zůstává parametrem."""
    _, inputs = _planned_paths(tmp_path, [target], mode)
    assert {
        "config/stage_networks.json",
        "results/refinement/networks_manifest.json",
        settings,
    } <= inputs["train_model"]
    assert "config/matrix.json" not in inputs["train_model"]


@pytest.mark.parametrize(
    ("mode", "resources"),
    [("synthetic", "build/smoketest"), ("mimic", "resources/mimic")],
)
def test_experiment_resources_sit_in_marked_root(
    tmp_path: Path, mode: str, resources: str
) -> None:
    """Stráž čte značku syntetiky v rodiči každého datového vstupu experimentu."""
    jobs, inputs = _planned_paths(tmp_path, ["experiment"], mode)
    paths = set().union(
        *(
            jobs[rule] | inputs[rule]
            for rule in ("train_model", "evaluate_model", "infer_model")
        )
    )
    prefixes = tuple(
        f"{resources}/{name}" for name in ("model", "predictions", "inference")
    )
    data = {Path(path) for path in paths if path.startswith(prefixes)}
    assert len(data) == 90
    assert {path.parent for path in data} == {Path(resources)}
