"""Pevné kořeny zápisu režimů pipeline a ochrana jejich výběru."""

from __future__ import annotations

import json
import shutil
from itertools import product
from pathlib import Path
from typing import cast

import pytest

from mediparse.entrypoints.workflow_code import normalization_rows
from mediparse.infrastructure.morphodita_model import CZECH_TAGGER
from mediparse.synthetic.infrastructure.synthetic_tables import SYNTHETIC_MIMIC_TABLES
from tests.support import MATRIX_ROWS, REPOSITORY
from tests.workflow_support import dry_run, planned_jobs


def _experiment_paths(resources: str, results: str, logs: str) -> set[str]:
    templates = (
        "{resources}/model-{row}-fold-{fold}",
        "{resources}/predictions-{row}-fold-{fold}.parquet",
        "{resources}/inference-{row}-fold-{fold}.parquet",
        "{results}/experiment/{row}/fold-{fold}/run_manifest.json",
        "{results}/experiment/{row}/fold-{fold}/training_costs.json",
        "{results}/experiment/{row}/fold-{fold}/inference_costs.json",
        "{results}/experiment/{row}/fold-{fold}/inference_manifest.json",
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
        | {
            path
            for row in ("en-classical", "en-embeddings", "en-networks")
            for fold in range(5)
            for path in (
                f"{resources}/validation-{row}-fold-{fold}.parquet",
                f"{results}/experiment/{row}/fold-{fold}/validation_manifest.json",
                f"{logs}/experiment/{row}/fold-{fold}/score_validation.log",
            )
        }
        | {
            f"{results}/experiment/en-classical/feature_importance.parquet",
            f"{results}/experiment/en-classical/feature_importance_manifest.json",
            f"{logs}/experiment/en-classical/feature_importance.log",
            f"{results}/experiment/calibration.parquet",
            f"{results}/experiment/calibration_bins.parquet",
            f"{results}/experiment/calibration_manifest.json",
            f"{logs}/experiment/calibration_table.log",
            f"{results}/experiment/runs.parquet",
            f"{logs}/experiment/run_table.log",
            f"{results}/experiment/pareto.parquet",
            f"{results}/experiment/cost_folds.parquet",
            f"{results}/experiment/cost_comparisons.parquet",
            f"{results}/experiment/classification_errors.parquet",
            f"{results}/experiment/variant_errors.parquet",
            f"{resources}/classification-errors.parquet",
            f"{results}/experiment/classification_errors_manifest.json",
            f"{logs}/experiment/error_analysis.log",
            f"{results}/experiment/normalization_quality.parquet",
            f"{results}/experiment/normalization_quality_manifest.json",
            f"{logs}/experiment/normalization_quality.log",
            f"{results}/experiment/quality.parquet",
            f"{results}/experiment/quality_manifest.json",
            f"{logs}/experiment/quality_table.log",
            f"{logs}/experiment/pareto_table.log",
        }
    )


def test_mimic_training_resources(tmp_path: Path) -> None:
    """Plán MIMIC rezervuje prostředky podle vítěze stupně."""
    jobs = planned_jobs(tmp_path, ["experiment", "--cores", "40"], "mimic")
    training = [job for job in jobs if job["rule"] == "train_model"]
    inferences = [job for job in jobs if job["rule"] == "infer_model"]
    cpu = [job for job in jobs if job["rule"] == "infer_model_cpu"]
    assert len(cpu) == 5
    assert {job["row"] for job in cpu} == {"en-networks"}
    assert {job["fold"] for job in cpu} == set(range(5))
    assert all(job["threads"] == 40 for job in cpu)
    assert all(
        str(CZECH_TAGGER.path) not in cast("list[str]", job["input"])
        for job in [*inferences, *cpu]
    )
    assert len(inferences) == 30
    assert all(job["threads"] == 40 for job in inferences)
    evaluations = [job for job in jobs if job["rule"] == "evaluate_model"]
    assert len(evaluations) == 6
    assert all(job["mem_mb"] == 32000 for job in evaluations)
    assert len(training) == 30
    for job in training:
        row = str(job["row"])
        expected = {
            "en-embeddings": (16, 0, 40000),
            "en-networks": (1, 1, 48000),
        }.get(row, (1, 0, 48000))
        assert (job["threads"], job["gpu"], job["mem_mb"]) == expected


def _planned_paths(
    tmp_path: Path, targets: list[str], mode: str | None = None
) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """Získá naplánované cesty úspěšného dry-runu.

    Returns:
        Výstupy, logy a benchmarky podle jmen pravidel.
    """
    jobs: dict[str, set[str]] = {}
    inputs: dict[str, set[str]] = {}
    for job in planned_jobs(tmp_path, targets, mode):
        rule = str(job["rule"])
        for kind in ("output", "log", "benchmark"):
            jobs.setdefault(rule, set()).update(cast("list[str]", job.get(kind, [])))
        inputs.setdefault(rule, set()).update(cast("list[str]", job.get("input", [])))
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
        "build_extraction_reference",
        "extract_entities",
        "extract_sex",
        "measure_text_table_gap",
        "evaluate_extraction",
        "analyze_extraction_errors",
        "measure_extraction_costs",
        "extraction_costs_table",
        "make_splits",
        "lemmatize_shard",
        "gather_lemmas",
        "train_model",
        "evaluate_model",
        "run_table",
        "pareto_table",
        "quality_table",
        "score_validation",
        "calibration_table",
        "feature_importance",
        "error_analysis",
        "normalization_quality",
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
        "build/smoketest/extraction-evidence.parquet",
        "build/smoketest/extraction_errors/errors.parquet",
        "build/smoketest/extraction_errors/expressions.parquet",
        "build/smoketest/extraction_errors/cues.parquet",
        "build/smoketest/extraction_errors/manifest.json",
        "logs/smoketest/extraction_errors/analyze_extraction_errors.log",
        "build/smoketest/extraction_costs/rules-cpu.json",
        "build/smoketest/extraction_costs/costs.parquet",
        "logs/smoketest/extraction_costs/rules-cpu.log",
        "logs/smoketest/extraction_costs/extraction_costs_table.log",
        "build/smoketest/cohort-cs.parquet",
        "logs/smoketest/synthetic_czech_cohort.log",
        "build/smoketest/parquet/synthetic.json",
        "build/smoketest/synthetic.json",
        "build/smoketest/parquet/discharge.parquet",
        "build/smoketest/parquet/diagnoses_icd.parquet",
        "build/smoketest/parquet/discharge.source.json",
        "build/smoketest/parquet/diagnoses_icd.source.json",
        "build/smoketest/parquet/procedures_icd.parquet",
        "build/smoketest/parquet/prescriptions.parquet",
        "build/smoketest/parquet/procedures_icd.source.json",
        "build/smoketest/parquet/prescriptions.source.json",
        "logs/smoketest/synthetic_mimic.log",
        "build/smoketest/parquet/patients.parquet",
        "build/smoketest/parquet/patients.source.json",
        "build/smoketest/sex_extraction/manifest.json",
        "logs/smoketest/sex_extraction/extract_sex.log",
        "build/smoketest/cohort.parquet",
        "build/smoketest/cohort/manifest.json",
        "build/smoketest/extraction_evaluation/summary.parquet",
        "build/smoketest/extraction_evaluation/entities.parquet",
        "build/smoketest/extraction_evaluation/overlaps.parquet",
        "build/smoketest/extraction_evaluation/manifest.json",
        "logs/smoketest/extraction_evaluation/evaluate_extraction.log",
        "build/smoketest/entity-extraction-rules.parquet",
        "build/smoketest/entity_extraction/rules.json",
        "logs/smoketest/entity_extraction/rules.log",
        "build/smoketest/text_table_gap/manifest.json",
        "logs/smoketest/text_table_gap/measure_text_table_gap.log",
        "build/smoketest/extraction-reference.parquet",
        "build/smoketest/extraction_reference/manifest.json",
        "logs/smoketest/extraction_reference/build_extraction_reference.log",
        "logs/smoketest/cohort/build_cohort.log",
        "build/smoketest/splits.parquet",
        "logs/smoketest/experiment/make_splits.log",
    }


def test_mimic_mode_writes_experiment_paths(tmp_path: Path) -> None:
    """MIMIC plánuje všech třicet běhů pod chráněnými a veřejnými kořeny."""
    jobs, inputs = _planned_paths(
        tmp_path, ["download_mimic", "experiment"], mode="mimic"
    )
    actual = set().union(
        *(
            jobs[name]
            for name in (
                "train_model",
                "evaluate_model",
                "infer_model",
                "run_table",
                "pareto_table",
                "quality_table",
                "score_validation",
                "calibration_table",
                "feature_importance",
                "error_analysis",
                "normalization_quality",
            )
        )
    )
    assert actual == _experiment_paths("resources/mimic", "results", "logs")
    cpu_paths = {
        f"{root}/en-networks/fold-{fold}/{name}"
        for fold in range(5)
        for root, name in (
            ("results/experiment", "inference_costs_cpu.json"),
            ("results/experiment", "inference_manifest_cpu.json"),
            ("results/experiment", "benchmarks/infer_model_cpu.tsv"),
            ("logs/experiment", "infer_model_cpu.log"),
        )
    } | {
        f"resources/mimic/inference-cpu-en-networks-fold-{fold}.parquet"
        for fold in range(5)
    }
    assert jobs["infer_model_cpu"] == cpu_paths
    assert {path for path in cpu_paths if path.endswith(".json")} <= inputs[
        "pareto_table"
    ]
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
    result = dry_run(tmp_path, ["smoketest", "--config", setting])

    assert result.returncode != 0
    assert message in result.stderr + result.stdout


def test_smoketest_absent_in_mimic_mode(tmp_path: Path) -> None:
    """Souhrn s ukázkou textu nesmí být dostupný nad reálnými daty."""
    result = dry_run(tmp_path, ["smoketest"], mode="mimic")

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


@pytest.mark.parametrize("mode", ["mimic", "synthetic"])
def test_czech_cohort_consumers_require_translation_provenance(
    tmp_path: Path, mode: str
) -> None:
    """Každý konzument české kohorty MIMIC čeká na ověření provenance."""
    if mode == "mimic":
        for relative in (
            "cohort-cs.parquet",
            "translation/cohort/requests.jsonl",
            "translation/cohort/quarantine/defects.json",
        ):
            path = tmp_path / "resources/mimic" / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        targets = [
            "resources/mimic/lemmas-cs.parquet",
            "resources/mimic/lemmas-en.parquet",
            "experiment",
        ]
    else:
        targets = ["build/smoketest/lemmas-cs.parquet"]
    jobs = planned_jobs(tmp_path, targets, mode)
    manifest = "results/translation/cohort.json"
    resources = "resources/mimic" if mode == "mimic" else "build/smoketest"
    consumers = [
        job
        for job in jobs
        if job["rule"] != "translation_corpus"
        and f"{resources}/cohort-cs.parquet" in cast("list[str]", job.get("input", []))
    ]
    assert len(consumers) >= 21
    if mode == "synthetic":
        assert all(
            manifest not in cast("list[str]", job.get("input", [])) for job in jobs
        )
        return
    assert all(manifest in cast("list[str]", job["input"]) for job in consumers)


def test_ner_target_scatters_cohort(tmp_path: Path) -> None:
    """Model NER naplánuje dvacet GPU dílů, složení a společnou extrakci."""
    jobs = planned_jobs(
        tmp_path, ["results/entity_extraction/clinical-mobilebert.json"], "mimic"
    )
    tagging = [job for job in jobs if job["rule"] == "tag_mentions"]
    assert len(tagging) == 20
    assert {
        path for job in tagging for path in cast("list[str]", job["benchmark"])
    } == {
        f"results/entity_extraction/mentions/benchmarks/clinical-mobilebert-{index}-of-20.tsv"
        for index in range(1, 21)
    }
    assert all(job["gpu"] == 1 for job in tagging)
    assert {job["scatteritem"] for job in tagging} == {
        f"{index}-of-20" for index in range(1, 21)
    }
    assert sum(job["rule"] == "gather_mentions" for job in jobs) == 1
    assert sum(job["rule"] == "extract_entities" for job in jobs) == 1


def test_normalization_rows_follow_intervention_order() -> None:
    """Pořadí odpovídá rozhodnutí 6, nezávisle na pořadí matice."""
    assert normalization_rows("config/matrix.json") == [
        "en-classical-nonorm",
        "en-classical-novariants",
        "en-classical",
    ]


@pytest.mark.parametrize(
    ("mode", "resources", "results"),
    [
        ("synthetic", "build/smoketest", "build/smoketest"),
        ("mimic", "resources/mimic", "results"),
    ],
)
def test_normalization_and_quality_use_separate_rows(
    tmp_path: Path,
    mode: str,
    resources: str,
    results: str,
) -> None:
    """Ablace vstupují jen do vlastní tabulky, hlavní srovnání je nepoužívá."""
    jobs = planned_jobs(tmp_path, ["experiment"], mode)
    for rule, rows in (
        ("quality_table", ["en-classical", "en-embeddings", "en-networks"]),
        (
            "normalization_quality",
            ["en-classical-nonorm", "en-classical-novariants", "en-classical"],
        ),
    ):
        job = next(item for item in jobs if item["rule"] == rule)
        inputs = cast("list[str]", job["input"])
        assert inputs == [
            *(
                f"{resources}/predictions-{row}-fold-{fold}.parquet"
                for row, fold in product(rows, range(5))
            ),
            *(f"{results}/experiment/{row}/metrics.parquet" for row in rows),
            *(f"{results}/experiment/{row}/evaluation_manifest.json" for row in rows),
            f"{resources}/cohort.parquet",
            "config/quality_intervals.json",
        ]


def test_extraction_costs_plan_has_five_exclusive_measurements(tmp_path: Path) -> None:
    """Reálný cíl má pravidla na CPU a oba modely na CPU i GPU, vždy bez souběhu."""
    jobs = planned_jobs(
        tmp_path, ["results/extraction_costs/costs.parquet", "--cores", "40"], "mimic"
    )
    measured = [job for job in jobs if job["rule"] == "measure_extraction_costs"]
    assert len(measured) == 5
    assert {(job["method"], job["device"]) for job in measured} == {
        ("rules", "cpu"),
        ("stanza-i2b2", "cpu"),
        ("stanza-i2b2", "cuda"),
        ("clinical-mobilebert", "cpu"),
        ("clinical-mobilebert", "cuda"),
    }
    assert all(job["threads"] == 40 for job in measured)
    assert sum(job["rule"] == "extraction_costs_table" for job in jobs) == 1


@pytest.mark.parametrize("mode", ["mimic", "synthetic"])
def test_czech_row_reads_czech_corpus(tmp_path: Path, mode: str) -> None:
    """Český řádek používá české vstupy, souhrny zůstávají anglické."""
    shutil.copytree(REPOSITORY / "config", tmp_path / "config")
    refinements = tmp_path / "results/refinement"
    shutil.copytree(REPOSITORY / "results/refinement", refinements)
    matrix = tmp_path / "config/matrix.json"
    body = json.loads(matrix.read_bytes())
    for stage in ("classical", "networks"):
        body["rows"].append({
            "id": f"cs-{stage}",
            "language": "cs",
            "stage": stage,
            "text_form": "lemmas",
        })
        manifest = json.loads((refinements / f"{stage}_manifest.json").read_bytes())
        manifest["language"] = "cs"
        output = refinements / f"cs-lemmas/{stage}_manifest.json"
        output.parent.mkdir(exist_ok=True)
        output.write_text(json.dumps(manifest), encoding="utf-8")
    matrix.write_text(json.dumps(body), encoding="utf-8")
    if mode == "mimic":
        for relative in (
            "cohort-cs.parquet",
            "translation/cohort/requests.jsonl",
            "translation/cohort/quarantine/defects.json",
        ):
            path = tmp_path / "resources/mimic" / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
    jobs = planned_jobs(tmp_path, ["experiment"], mode)
    resources, results = (
        ("resources/mimic", "results")
        if mode == "mimic"
        else ("build/smoketest", "build/smoketest")
    )
    corpus_inputs = {
        f"{resources}/cohort-cs.parquet",
        f"{resources}/lemmas-cs.parquet",
        f"{results}/lemmatization/cs.json",
    }
    required_by_rule = {
        "train_model": corpus_inputs
        | {
            f"{resources}/splits.parquet",
            "results/refinement/cs-lemmas/classical_manifest.json",
        },
        "infer_model": corpus_inputs | {str(CZECH_TAGGER.path)},
        "evaluate_model": {f"{resources}/cohort-cs.parquet"},
    }
    for rule, required in required_by_rule.items():
        selected = [
            job
            for job in jobs
            if job["rule"] == rule and job.get("row") == "cs-classical"
        ]
        assert selected
        for job in selected:
            inputs = set(cast("list[str]", job["input"]))
            assert required <= inputs
            assert f"{resources}/cohort.parquet" not in inputs
            assert f"{resources}/lemmas-en.parquet" not in inputs
            assert ("results/translation/cohort.json" in inputs) == (mode == "mimic")
    summary_rules = {
        "run_table",
        "quality_table",
        "calibration_table",
        "pareto_table",
        "error_analysis",
        "normalization_quality",
    }
    assert summary_rules <= {job["rule"] for job in jobs}
    for job in jobs:
        inputs = cast("list[str]", job.get("input", []))
        if job["rule"] in summary_rules:
            assert not any(
                "cs-classical" in path or "cs-networks" in path for path in inputs
            )
        assert not (
            job["rule"] == "infer_model_cpu" and job.get("row") == "cs-networks"
        )
        if str(job.get("row", "")).startswith("en-"):
            assert not any("-cs" in path for path in inputs)
