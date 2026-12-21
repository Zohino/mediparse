"""Pevná syntetická provenance pro testy manifestů a jejich kontraktu s R."""

import hashlib
from typing import Final

from mediparse.domain.costs import (
    BatchThroughput,
    ColdStart,
    GpuMeasurement,
    GpuUsage,
    InferenceCosts,
    LatencyPlan,
    ModelSize,
    latency,
)
from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.environment import Environment, GpuDevice, Hardware
from mediparse.domain.evaluation import DecisionMetrics, DiagnosisMetrics, FoldSpread
from mediparse.domain.model_input import ModelInput, TextPreprocessing
from mediparse.domain.run_manifest import (
    EvaluatedFold,
    EvaluationManifest,
    InferenceManifest,
    RefinementCandidate,
    RunManifest,
    StageRefinementManifest,
)
from tests.model_support import BEST_PARAMS
from tests.support import REPOSITORY, REVISION


def training_manifest(
    *,
    row_id: str = "row",
    predictions_sha256: str = "a" * 64,
    dataset_sha256: str = "b" * 64,
    split_sha256: str = "c" * 64,
) -> RunManifest:
    """Sestaví úplný manifest z pevných hodnot a dodaných otisků.

    Returns:
        Syntetický manifest bez závislosti na stroji a instalovaných verzích.
    """
    return RunManifest(
        row_id=row_id,
        fold=0,
        stage="classical",
        ablation=None,
        tuning_trials=20,
        refinement_sha256="f" * 64,
        predictions_sha256=predictions_sha256,
        dataset_sha256=dataset_sha256,
        split_sha256=split_sha256,
        config_sha256="d" * 64,
        parameters=BEST_PARAMS,
        thresholds=dict.fromkeys(Diagnosis, 0.25),
        validation_parts=3,
        stage_config_sha256="e" * 64,
        best_epoch=None,
        converged=True,
        seed=0,
        split_seed=0,
        split_folds=2,
        diagnostic_strip=None,
        input=ModelInput(
            strip_diagnostic_sections=False,
            text_preprocessing=TextPreprocessing.NONE,
            lemmatized=False,
        ),
        lemmas_sha256=None,
        text_normalization=None,
        model="synthetic classifier",
        model_revision=None,
        tokenizer_revision=None,
        environment=Environment(packages={"python": "3.13.0"}, source=REVISION),
        hardware=Hardware(
            cpu_model="Synthetic CPU",
            logical_cores=8,
            available_cores=2,
            memory_bytes=1024,
            gpus=(),
        ),
    )


def refinement_manifest(**changes: object) -> StageRefinementManifest:
    """Sestaví manifest dvou syntetických rodin s různým cílem kontroly.

    Returns:
        Manifest s vítěznou druhou větví a pevným prostředím.
    """
    training = training_manifest()
    candidates = tuple(
        RefinementCandidate(
            stage_trial=i,
            branch=branch,
            params={"branch": branch},
            stage_macro_f1=0.9 - i / 10,
            check_macro_f1=value,
        )
        for i, (branch, value) in enumerate((
            ("word/logreg", 0.6),
            ("word/linear_svm", 0.8),
        ))
    )
    return StageRefinementManifest.model_validate(
        {
            "dataset_sha256": "a" * 64,
            "stage_config_sha256": "b" * 64,
            "refinement_config_sha256": "c" * 64,
            "matrix_sha256": "d" * 64,
            "stage_manifest_sha256": "e" * 64,
            "stage_results_sha256": "f" * 64,
            "split_seed": 0,
            "split_folds": 2,
            "split_sha256": "a" * 64,
            "seed": 0,
            "folds": 2,
            "jobs": 1,
            "tuning_trials": 6,
            "random_startup_trials": 1,
            "candidates": candidates,
            "best_trial": 1,
            "best_params": {"branch": "word/linear_svm"},
            "best_macro_f1": 0.8,
            "completed_trials": 7,
            "nonconverged_trials": 0,
            "sampler": "synthetic sampler",
            "pruner": "no pruning",
            "seconds": 1.0,
            "development_notes": 100,
            "development_patients": 100,
            "results_sha256": "b" * 64,
            "predictions_sha256": "c" * 64,
            "diagnostic_strip": None,
            "text_preprocessing": {"word": TextPreprocessing.NONE},
            "text_normalization": {"word": None},
            "environment": training.environment,
            "hardware": training.hardware,
        }
        | changes
    )


METRIC_ROWS = (
    DiagnosisMetrics(
        "smoketest",
        Diagnosis.DIABETES,
        40,
        12,
        DecisionMetrics(0.5, 0.25, 0.75, 0.875),
        FoldSpread(0.9, 0.1),
        FoldSpread(0.8, 0.2),
    ),
    DiagnosisMetrics(
        "smoketest",
        Diagnosis.COPD,
        40,
        10,
        DecisionMetrics(0.6, 0.3, 0.4, 0.85),
        FoldSpread(0.7, 0.1),
        FoldSpread(0.55, 0.2),
    ),
)


CONTRACTS: Final = REPOSITORY / "tests" / "fixtures" / "contracts"


def evaluation_manifest() -> EvaluationManifest:
    """Sestaví pevný manifest evaluace navazující na bajty fixture tréninku.

    Returns:
        Manifest s otisky vypočtenými nezávislým orákulem hashlib.
    """
    training = training_manifest(row_id="smoketest")
    return EvaluationManifest(
        row_id=training.row_id,
        folds=tuple(
            EvaluatedFold(
                fold=k,
                training_manifest_sha256=hashlib.sha256(
                    (CONTRACTS / "run_manifest.json").read_bytes()
                ).hexdigest(),
                predictions_sha256=training.predictions_sha256,
            )
            for k in range(2)
        ),
        metrics_sha256="c" * 64,
        dataset_sha256=training.dataset_sha256,
        split_sha256=training.split_sha256,
        environment=training.environment,
    )


FAKE_GPU: Final = GpuDevice(name="Fake GPU", memory_total_bytes=1000)


def gpu_usage(
    energy: float | None = 3.5,
    peak: int = 300,
    *,
    start: int = 100,
    device: GpuDevice = FAKE_GPU,
) -> GpuUsage:
    """Sestaví měření jednoho syntetického GPU.

    Returns:
        Měření daného zařízení, energie, výchozí paměti a špičky.
    """
    return GpuUsage(
        device=device,
        energy_joules=energy,
        memory_used_start_bytes=start,
        memory_used_peak_bytes=peak,
    )


def inference_costs(
    gpus: tuple[GpuDevice, ...], usages: tuple[GpuUsage, ...]
) -> InferenceCosts:
    """Sestaví syntetické měření pro testy nákladů.

    Returns:
        Měření s pevnými hodnotami a dodanými zařízeními.
    """
    return InferenceCosts(
        device="cpu",
        size=ModelSize(file_bytes=1, parameters=1),
        cold_start=ColdStart(
            load_seconds=0.0,
            first_call_seconds=0.0,
            gpu=GpuMeasurement(
                seconds=0.0,
                devices=tuple(gpu_usage(device=device) for device in gpus),
            ),
        ),
        training_manifest_sha256="a" * 64,
        threads=2,
        plan=LatencyPlan(warmup=0, samples=1, seed=0),
        latency=latency([0.1]),
        batch=BatchThroughput(
            notes=1, seconds=0.1, cpu_seconds=0.0, cpu_package_joules=None
        ),
        hardware=Hardware(
            cpu_model="Synthetic CPU",
            logical_cores=2,
            available_cores=1,
            memory_bytes=1024,
            gpus=gpus,
        ),
        gpu=GpuMeasurement(seconds=1.0, devices=usages),
    )


def inference_manifest() -> InferenceManifest:
    """Sestaví syntetický manifest inference s pevným otiskem.

    Returns:
        Manifest s pevným syntetickým prostředím a otisky.
    """
    return InferenceManifest(
        training_manifest_sha256="b" * 64,
        model_files_sha256="b" * 64,
        predictions_sha256="b" * 64,
        inference_sha256="b" * 64,
        borderline_labels=0,
        max_score_difference=0.0,
        dataset_sha256="b" * 64,
        lemmas_sha256=None,
        diagnostic_strip=None,
        decision_rule_sha256="b" * 64,
        environment=training_manifest().environment,
    )
