"""Stráž veřejných kroků a nativní cesta syntetiky v prostředí Codexu.

Pokrývá také celou cestu trénink → evaluace a odmítnutí predikcí, které po tréninku
změnily obsah.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from functools import partial
from itertools import count
from typing import TYPE_CHECKING, Final
from unittest.mock import Mock

import pytest

from mediparse.domain.language import Language
from mediparse.domain.model_input import TextForm
from mediparse.entrypoints import (
    assertion_evaluation,
    calibration_table,
    cohort,
    entity_extraction,
    error_analysis,
    extraction_costs,
    extraction_errors,
    extraction_evaluation,
    extraction_reference,
    feature_importance,
    mention_tagging,
    mimic_parquet,
    model_evaluation,
    model_inference,
    model_training,
    note_lemmatization,
    quality_table,
    sex_extraction,
    split_materialization,
    stage_refinement,
    stage_tuning,
    text_table_gap,
    unlinked_expressions,
    validation_scoring,
    wall_power,
)
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.entrypoints.stage_composition import StageProcess
from mediparse.infrastructure.perf_clock import PerfCounterClock
from mediparse.infrastructure.prediction_table import ParquetPredictionTable
from mediparse.infrastructure.table_provenance import write_table_provenance
from mediparse.infrastructure.windows_energy import WindowsPackageEnergy
from mediparse.synthetic.entrypoints import czech_cohort
from tests.model_support import split_config_json
from tests.note_slots_support import extraction_paths
from tests.support import (
    REPOSITORY,
    REPOSITORY_ASSERTION_RULES,
    REPOSITORY_DIAGNOSIS_CANDIDATES,
    REPOSITORY_ENTITY_SELECTION,
    REPOSITORY_EXTRACTION_CATEGORIES,
    REPOSITORY_EXTRACTION_TERMS,
    REPOSITORY_INPUT_CORPUS,
    REPOSITORY_MEASUREMENT_PROTOCOL,
    REPOSITORY_SECTION_HEADERS,
    REPOSITORY_TRAINING_SETTINGS,
    fixed_revision,
    mark_synthetic,
    repository_corpus,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path

BLOCKED: Final = {"CODEX_THREAD_ID": "x"}


def _steps(root: Path, environ: Mapping[str, str]) -> dict[str, partial[ExitCode]]:
    tables = root / "mimic/parquet"
    notes = root / "cohort.parquet"
    split = root / "splits.parquet"
    model = root / "model"
    predictions = root / "predictions.parquet"
    config = root / "split-config.json"
    config.write_text(json.dumps(split_config_json()), encoding="utf-8")
    steps = {
        "assertion_evaluation": partial(
            assertion_evaluation.run,
            paths=assertion_evaluation.AssertionEvaluationPaths(
                notes=root / "ext-notes/notes.csv",
                labels=root / "ext-notes/labels.csv",
                rules=REPOSITORY_ASSERTION_RULES,
                config=REPOSITORY / "config/ext_notes.json",
                mentions=root / "assertion/development.parquet",
                manifest=root / "assertion/development.json",
            ),
            part="development",
            revision=fixed_revision,
            environ=environ,
        ),
        "mimic_parquet": partial(
            mimic_parquet.run,
            table=tables / "table.csv.gz",
            inventory=root / "inventory.json",
            parquet=root / "converted.parquet",
            environ=environ,
        ),
        "cohort": partial(
            cohort.run,
            paths=cohort.CohortPaths(
                discharge=tables / "discharge.parquet",
                diagnoses=tables / "diagnoses_icd.parquet",
                candidates=REPOSITORY_DIAGNOSIS_CANDIDATES,
                corpus_rule=REPOSITORY_INPUT_CORPUS,
                cohort=notes,
                manifest=root / "cohort/manifest.json",
            ),
            revision=fixed_revision,
            environ=environ,
        ),
        "sex_extraction": partial(
            sex_extraction.run,
            paths=sex_extraction.SexExtractionPaths(
                cohort=notes,
                patients=tables / "patients.parquet",
                lexicon=REPOSITORY_SECTION_HEADERS,
                manifest=root / "sex_extraction/manifest.json",
            ),
            revision=fixed_revision,
            environ=environ,
        ),
        "extraction_reference": partial(
            extraction_reference.run,
            paths=extraction_reference.ExtractionReferencePaths(
                cohort=notes,
                discharge=tables / "discharge.parquet",
                diagnoses=tables / "diagnoses_icd.parquet",
                procedures=tables / "procedures_icd.parquet",
                prescriptions=tables / "prescriptions.parquet",
                candidates=REPOSITORY_DIAGNOSIS_CANDIDATES,
                terms=REPOSITORY_EXTRACTION_TERMS,
                icd=REPOSITORY / "resources/icd",
                reference=root / "extraction-reference.parquet",
                manifest=root / "extraction_reference/manifest.json",
            ),
            revision=fixed_revision,
            environ=environ,
        ),
        "entity_extraction": partial(
            entity_extraction.run,
            paths=replace(
                extraction_paths(root),
                slots=root / "entity-extraction-rules.parquet",
                manifest=root / "entity_extraction/rules.json",
            ),
            revision=fixed_revision,
            environ=environ,
        ),
        "extraction_costs": partial(
            extraction_costs.run,
            paths=extraction_costs.ExtractionCostsPaths(
                cohort=notes,
                terms=REPOSITORY_EXTRACTION_TERMS,
                candidates=REPOSITORY_DIAGNOSIS_CANDIDATES,
                lexicon=REPOSITORY_SECTION_HEADERS,
                categories=REPOSITORY_EXTRACTION_CATEGORIES,
                selection=REPOSITORY_ENTITY_SELECTION,
                assertion=REPOSITORY_ASSERTION_RULES,
                protocol=REPOSITORY_MEASUREMENT_PROTOCOL,
                slots_manifest=root / "entity_extraction/rules.json",
                costs=root / "extraction_costs/rules-cpu.json",
            ),
            method="rules",
            device="cpu",
            threads=2,
            revision=fixed_revision,
            environ=environ,
            clock=Mock(now=partial(next, count(0.0, 30.0))),
            package_energy=Mock(read_joules=Mock(return_value=None)),
            cuda_visible_devices=None,
            cuda_device_order=None,
        ),
        "extraction_evaluation": partial(
            extraction_evaluation.run,
            paths=extraction_evaluation.ExtractionEvaluationPaths(
                methods=("rules",),
                slots=(root / "entity-extraction-rules.parquet",),
                slots_manifests=(root / "entity_extraction/rules.json",),
                reference=root / "extraction-reference.parquet",
                reference_manifest=root / "extraction_reference/manifest.json",
                discharge=tables / "discharge.parquet",
                diagnoses=tables / "diagnoses_icd.parquet",
                lexicon=REPOSITORY_SECTION_HEADERS,
                categories=REPOSITORY_EXTRACTION_CATEGORIES,
                selection=REPOSITORY_ENTITY_SELECTION,
                summary=root / "extraction_evaluation/summary.parquet",
                entities=root / "extraction_evaluation/entities.parquet",
                overlaps=root / "extraction_evaluation/overlaps.parquet",
                manifest=root / "extraction_evaluation/manifest.json",
            ),
            revision=fixed_revision,
            environ=environ,
        ),
        "extraction_errors": partial(
            extraction_errors.run,
            paths=extraction_errors.ExtractionErrorsPaths(
                cohort=notes,
                methods=("rules",),
                slots=(root / "entity-extraction-rules.parquet",),
                slots_manifests=(root / "entity_extraction/rules.json",),
                reference=root / "extraction-reference.parquet",
                reference_manifest=root / "extraction_reference/manifest.json",
                terms=REPOSITORY_EXTRACTION_TERMS,
                candidates=REPOSITORY_DIAGNOSIS_CANDIDATES,
                lexicon=REPOSITORY_SECTION_HEADERS,
                categories=REPOSITORY_EXTRACTION_CATEGORIES,
                selection=REPOSITORY_ENTITY_SELECTION,
                assertion=REPOSITORY_ASSERTION_RULES,
                evidence=root / "extraction-evidence.parquet",
                errors=root / "extraction_errors/errors.parquet",
                expressions=root / "extraction_errors/expressions.parquet",
                cues=root / "extraction_errors/cues.parquet",
                manifest=root / "extraction_errors/manifest.json",
            ),
            revision=fixed_revision,
            environ=environ,
        ),
        "text_table_gap": partial(
            text_table_gap.run,
            paths=text_table_gap.TextTableGapPaths(
                slots=root / "entity-extraction-rules.parquet",
                reference=root / "extraction-reference.parquet",
                slots_manifest=root / "entity_extraction/rules.json",
                reference_manifest=root / "extraction_reference/manifest.json",
                lexicon=REPOSITORY_SECTION_HEADERS,
                categories=REPOSITORY_EXTRACTION_CATEGORIES,
                selection=REPOSITORY_ENTITY_SELECTION,
                manifest=root / "text_table_gap/manifest.json",
            ),
            revision=fixed_revision,
            environ=environ,
        ),
        "synthetic_czech_cohort": partial(
            czech_cohort.run,
            paths=czech_cohort.CzechCohortPaths(
                cohort=notes,
                czech=REPOSITORY / "resources/synthetic/cs.parquet",
                output=root / "cohort-cs.parquet",
            ),
            environ=environ,
        ),
        "split_materialization": partial(
            split_materialization.run,
            cohort=notes,
            config=config,
            output=split,
            environ=environ,
        ),
        "tag_mentions": partial(
            mention_tagging.run_shard,
            paths=mention_tagging.ShardPaths(
                cohort=notes,
                config=REPOSITORY / "config/ner_models.json",
                mentions=root / "mentions-part.parquet",
            ),
            model="stanza-i2b2",
            scatteritem="1-of-1",
            environ=environ,
        ),
        "gather_mentions": partial(
            mention_tagging.run_assembly,
            paths=mention_tagging.AssemblyPaths(
                cohort=notes,
                config=REPOSITORY / "config/ner_models.json",
                parts=(root / "mentions-part.parquet",),
                mentions=root / "mentions.parquet",
                manifest=root / "mentions.json",
            ),
            model="stanza-i2b2",
            revision=fixed_revision,
            environ=environ,
        ),
        "lemmatize_shard": partial(
            note_lemmatization.run_shard,
            root=REPOSITORY,
            paths=note_lemmatization.ShardPaths(
                cohort=notes,
                lemmas=root / "lemma-part.parquet",
            ),
            language="en",
            scatteritem="1-of-1",
            environ=environ,
        ),
        "gather_lemmas": partial(
            note_lemmatization.run_assembly,
            root=REPOSITORY,
            paths=note_lemmatization.AssemblyPaths(
                cohort=notes,
                parts=(root / "lemma-part.parquet",),
                lemmas=root / "lemmas-en.parquet",
                manifest=root / "lemmatization.json",
            ),
            language="en",
            revision=fixed_revision,
            environ=environ,
        ),
        "model_training": partial(
            model_training.run,
            row_id="en-classical",
            fold=0,
            paths=model_training.TrainingPaths(
                stage=REPOSITORY / "config/stage_classical.json",
                corpus=repository_corpus(notes, split),
                settings=REPOSITORY_TRAINING_SETTINGS,
                matrix=REPOSITORY / "config/matrix.json",
                refinement=REPOSITORY / "results/refinement/classical_manifest.json",
                model=model,
                predictions=predictions,
                manifest=root / "run_manifest.json",
                costs=root / "training_costs.json",
            ),
            revision=fixed_revision,
            cuda_visible_devices="",
            cuda_device_order=None,
            environ=environ,
        ),
        "stage_refinement": partial(
            stage_refinement.run,
            paths=stage_refinement.StageRefinementPaths(
                language=Language.EN,
                text_form=TextForm.DICTIONARY,
                corpus=repository_corpus(notes, split),
                config=root / "missing.json",
                stage_results=root / "missing-results",
                stage_manifest=root / "missing-manifest",
                refinement=root / "missing-refinement",
                matrix=root / "missing-matrix",
                out=root / "refinement/trials",
                predictions=root / "refinement/predictions",
                checkpoint=root / "refinement/checkpoint",
                manifest=root / "refinement/manifest",
                embeddings=root / "embeddings",
                scratch=root / "scratch",
            ),
            process=StageProcess(
                revision=fixed_revision, clock=PerfCounterClock(), environ=environ
            ),
        ),
        "stage_tuning": partial(
            stage_tuning.run,
            paths=stage_tuning.StageTuningPaths(
                corpus=repository_corpus(notes, split),
                config=root / "missing.json",
                out=root / "stage/trials.parquet",
                predictions=root / "stage/predictions.parquet",
                manifest=root / "stage/manifest.json",
                checkpoint=root / "stage/checkpoint",
                embeddings=root / "stage/embeddings",
                scratch=root / "stage/scratch",
            ),
            process=StageProcess(
                revision=fixed_revision, clock=PerfCounterClock(), environ=environ
            ),
        ),
        "model_evaluation": partial(
            model_evaluation.run,
            paths=model_evaluation.EvaluationPaths(
                predictions=(predictions, root / "predictions-1.parquet"),
                cohort=notes,
                split=split,
                metrics=root / "metrics.parquet",
                training_manifests=(
                    root / "run_manifest.json",
                    root / "run_manifest-1.json",
                ),
                manifest=root / "evaluation_manifest.json",
            ),
            revision=fixed_revision,
            environ=environ,
        ),
        "validation_scoring": partial(
            validation_scoring.run,
            paths=validation_scoring.ValidationScoringPaths(
                cohort=notes,
                lemmas=root / "lemmas-en.parquet",
                split=split,
                model=model,
                predictions=predictions,
                training_manifest=root / "run_manifest.json",
                inference_manifest=root / "inference_manifest.json",
                lexicon=REPOSITORY_SECTION_HEADERS,
                scores=root / "validation.parquet",
                manifest=root / "validation.json",
            ),
            device="cpu",
            revision=fixed_revision,
            environ=environ,
        ),
        "calibration_table": partial(
            calibration_table.run,
            paths=calibration_table.CalibrationTablePaths(
                plan=REPOSITORY / "config/calibration.json",
                predictions=(predictions, root / "predictions-1.parquet"),
                folds=2,
                metrics=(root / "metrics.parquet",),
                evaluations=(root / "evaluation_manifest.json",),
                cohort=notes,
                scores=(root / "validation.parquet", root / "validation-1.parquet"),
                validations=(root / "validation.json", root / "validation-1.json"),
                output=root / "calibration.parquet",
                bins=root / "calibration_bins.parquet",
                manifest=root / "calibration.json",
            ),
            revision=fixed_revision,
            environ=environ,
        ),
        "quality_table": partial(
            quality_table.run,
            paths=quality_table.QualityTablePaths(
                predictions=(predictions, root / "predictions-1.parquet"),
                folds=2,
                metrics=(root / "metrics.parquet",),
                evaluations=(root / "evaluation_manifest.json",),
                cohort=notes,
                plan=REPOSITORY / "config/quality_intervals.json",
                output=root / "quality.parquet",
                manifest=root / "quality.json",
            ),
            revision=fixed_revision,
            environ=environ,
        ),
        "feature_importance": partial(
            feature_importance.run,
            paths=feature_importance.FeatureImportancePaths(
                models=(model, root / "model-1"),
                predictions=(predictions, root / "predictions-1.parquet"),
                training_manifests=(
                    root / "run_manifest.json",
                    root / "run_manifest-1.json",
                ),
                inference_manifests=(
                    root / "inference_manifest.json",
                    root / "inference_manifest-1.json",
                ),
                metrics=root / "metrics.parquet",
                evaluation=root / "evaluation_manifest.json",
                cohort=notes,
                lemmas=root / "lemmas-en.parquet",
                lexicon=REPOSITORY_SECTION_HEADERS,
                output=root / "feature_importance.parquet",
                manifest=root / "feature_importance_manifest.json",
            ),
            revision=fixed_revision,
            environ=environ,
        ),
        "error_analysis": partial(
            error_analysis.run,
            paths=error_analysis.ErrorAnalysisPaths(
                predictions=(predictions, root / "predictions-1.parquet"),
                folds=2,
                metrics=(root / "metrics.parquet",),
                evaluations=(root / "evaluation_manifest.json",),
                cohort=notes,
                terms=REPOSITORY_EXTRACTION_TERMS,
                candidates=REPOSITORY_DIAGNOSIS_CANDIDATES,
                lexicon=REPOSITORY_SECTION_HEADERS,
                assertion=REPOSITORY_ASSERTION_RULES,
                mentions=root / "classification_errors.parquet",
                variants=root / "variant_errors.parquet",
                examples=root / "classification-errors.parquet",
                manifest=root / "classification_errors.json",
            ),
            revision=fixed_revision,
            environ=environ,
        ),
        "wall_power": partial(
            wall_power.run,
            paths=replace(
                wall_power.WallPowerPaths.by_convention(
                    row="row", fold=0, device="cpu", data=root, results=root / "results"
                ),
                model=model,
                predictions=predictions,
            ),
            device="cpu",
            row="row",
            fold=0,
            threads=2,
            revision=fixed_revision,
            meter=Mock(),
            pause=Mock(),
            environ=environ,
        ),
        "model_inference": partial(
            model_inference.run,
            package_energy=WindowsPackageEnergy(powershell=root / "missing"),
            revision=fixed_revision,
            threads=2,
            device="cpu",
            paths=model_inference.InferencePaths(
                lemmas=root / "lemmas-en.parquet",
                cohort=notes,
                training_manifest=root / "run_manifest.json",
                protocol=REPOSITORY_MEASUREMENT_PROTOCOL,
                manifest=root / "inference_manifest.json",
                lexicon=REPOSITORY_SECTION_HEADERS,
                model=model,
                predictions=predictions,
                inference=root / "inference.parquet",
                costs=root / "inference_costs.json",
            ),
            cuda_visible_devices="",
            cuda_device_order=None,
            environ=environ,
        ),
    }

    steps["entity_extraction_mentions"] = partial(
        steps["entity_extraction"],
        paths=replace(
            steps["entity_extraction"].keywords["paths"],
            mentions=root / "mentions.parquet",
            mentions_manifest=root / "mentions.json",
        ),
    )
    steps["unlinked_expressions"] = partial(
        unlinked_expressions.run,
        paths=unlinked_expressions.UnlinkedExpressionsPaths(
            cohort=notes,
            mentions=root / "mentions.parquet",
            mentions_manifest=root / "mentions.json",
            slots_manifest=root / "entity_extraction/stanza-i2b2.json",
            terms=REPOSITORY_EXTRACTION_TERMS,
            candidates=REPOSITORY_DIAGNOSIS_CANDIDATES,
            all_expressions=root / "all-expressions.parquet",
            expressions=root / "expressions.parquet",
            manifest=root / "expressions.json",
        ),
        environ=environ,
        revision=fixed_revision,
    )
    return steps


def _prepare_inventory(root: Path, inputs: Mapping[str, Path]) -> None:
    table = inputs["table"]
    (root / "inventory.json").write_text(
        json.dumps({
            "file": table.name,
            "sha256": hashlib.sha256(b"not parquet").hexdigest(),
            "bytes": len(b"not parquet"),
            "records": 1,
            "columns": ["a"],
        }),
        encoding="utf-8",
    )


def _prepare_sources(_root: Path, inputs: Mapping[str, Path]) -> None:
    for path in inputs.values():
        write_table_provenance(
            path,
            source=f"https://mediparse.invalid/synthetic/{path.stem}",
            source_sha256=hashlib.sha256(b"not parquet").hexdigest(),
        )


@dataclass(frozen=True)
class _GuardCase:
    inputs: tuple[str, ...]
    corpus: bool = False
    native: bool = True
    prepare: Callable[[Path, Mapping[str, Path]], None] | None = None


GUARD_CASES: Final = {
    "assertion_evaluation": _GuardCase(("notes", "labels"), native=False),
    "mimic_parquet": _GuardCase(("table",), prepare=_prepare_inventory),
    "cohort": _GuardCase(("discharge", "diagnoses"), prepare=_prepare_sources),
    "extraction_reference": _GuardCase(
        ("cohort", "discharge", "diagnoses", "procedures", "prescriptions"), native=True
    ),
    "sex_extraction": _GuardCase(("cohort", "patients")),
    "entity_extraction": _GuardCase(("cohort",)),
    "extraction_costs": _GuardCase(("cohort",)),
    "entity_extraction_mentions": _GuardCase(("cohort", "mentions"), native=False),
    "unlinked_expressions": _GuardCase(("cohort", "mentions"), native=False),
    "tag_mentions": _GuardCase(("cohort",), native=False),
    "gather_mentions": _GuardCase(("cohort", "parts"), native=False),
    "extraction_evaluation": _GuardCase((
        "slots",
        "reference",
        "discharge",
        "diagnoses",
    )),
    "extraction_errors": _GuardCase(("cohort", "slots", "reference")),
    "text_table_gap": _GuardCase(("slots", "reference")),
    "synthetic_czech_cohort": _GuardCase(("cohort",)),
    "split_materialization": _GuardCase(("cohort",)),
    "lemmatize_shard": _GuardCase(("cohort",)),
    "gather_lemmas": _GuardCase(("cohort", "parts")),
    "model_training": _GuardCase(("cohort", "lemmas", "split"), corpus=True),
    "stage_refinement": _GuardCase(
        ("cohort", "lemmas", "split"), corpus=True, native=False
    ),
    "stage_tuning": _GuardCase(
        ("cohort", "lemmas", "split"), corpus=True, native=False
    ),
    "model_evaluation": _GuardCase(("predictions", "cohort", "split")),
    "validation_scoring": _GuardCase(
        ("cohort", "lemmas", "split", "model", "predictions"), native=False
    ),
    "calibration_table": _GuardCase(("predictions", "scores", "cohort"), native=False),
    "quality_table": _GuardCase(("predictions", "cohort")),
    "error_analysis": _GuardCase(("predictions", "cohort")),
    "model_inference": _GuardCase(("cohort", "lemmas", "model", "predictions")),
    "feature_importance": _GuardCase(
        ("cohort", "lemmas", "models", "predictions"), native=False
    ),
    "wall_power": _GuardCase(
        ("cohort", "lemmas", "model", "predictions"), native=False
    ),
}


@pytest.mark.parametrize(
    ("entrypoint", "unmarked"),
    [(name, item) for name, case in GUARD_CASES.items() for item in case.inputs],
)
def test_entrypoint_refuses_before_opening_input(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    entrypoint: str,
    unmarked: str,
) -> None:
    """Každý datový vstup má vlastní stráž před otevřením a bez nového výstupu."""
    step = _steps(tmp_path, BLOCKED)[entrypoint]
    case = GUARD_CASES[entrypoint]
    paths = step.keywords.get("paths")
    data_paths = paths.corpus if paths is not None and case.corpus else paths
    inputs: dict[str, Path] = {}
    for name in case.inputs:
        if data_paths is None:
            path = step.keywords[name]
        elif isinstance(getattr(data_paths, name), tuple):
            path = getattr(data_paths, name)[-1]
        else:
            path = getattr(data_paths, name)
        inputs[name] = tmp_path / name / path.name
    for name, path in inputs.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"not parquet")
        if name != unmarked:
            mark_synthetic(path.parent)
    if case.prepare is not None:
        case.prepare(tmp_path, inputs)

    if paths is None:
        arguments = inputs
    elif case.corpus:
        arguments = {"paths": replace(paths, corpus=replace(paths.corpus, **inputs))}
    else:
        replacements = _guard_replacements(paths, inputs)
        arguments = {"paths": replace(paths, **replacements)}
    before = set(tmp_path.rglob("*"))
    assert step(**arguments) is ExitCode.REFUSED

    assert "Agent Codex nesmí číst data MIMIC" in caplog.text
    assert str(inputs[unmarked].parent) in caplog.text
    assert set(tmp_path.rglob("*")) == before


@pytest.mark.usefixtures("synthetic_tables")
def test_native_synthetic_pipeline_under_codex(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Značky dovolí celou cestu smoketestu; odebrání značky artefaktů zastaví split."""
    steps = _steps(tmp_path, BLOCKED)
    for name, case in GUARD_CASES.items():
        if name != "mimic_parquet" and case.native:
            assert steps[name]() is ExitCode.OK, name
            if name == "model_training":
                _train_second_fold(steps[name])
            if name == "error_analysis":
                paths = steps[name].keywords["paths"]
                manifest = json.loads(paths.manifest.read_text(encoding="utf-8"))
                assert manifest["configs_sha256"] == {
                    key: hashlib.sha256(getattr(paths, key).read_bytes()).hexdigest()
                    for key in ("terms", "candidates", "lexicon", "assertion")
                }

    (tmp_path / "synthetic.json").unlink()
    assert steps["split_materialization"]() is ExitCode.REFUSED
    assert "Agent Codex nesmí číst data MIMIC" in caplog.text


@pytest.mark.usefixtures("synthetic_tables")
def test_changed_predictions_after_training_are_refused(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Evaluace odmítne predikce změněné po tréninku se zachovanými klíči a splitem."""
    steps = _steps(tmp_path, BLOCKED)
    for name in (
        "cohort",
        "split_materialization",
        "model_training",
        "model_evaluation",
    ):
        assert steps[name]() is ExitCode.OK
        if name == "model_training":
            _train_second_fold(steps[name])
    table = ParquetPredictionTable(tmp_path / "predictions-1.parquet")
    first, *rest = table.read()
    changed = tmp_path / "changed_predictions.parquet"
    ParquetPredictionTable(changed).write([
        replace(first, predicted=not first.predicted, score=-first.score),
        *rest,
    ])
    metrics = tmp_path / "changed" / "metrics.parquet"
    manifest = tmp_path / "changed" / "evaluation_manifest.json"

    step = steps["model_evaluation"]
    code = step(
        paths=replace(
            step.keywords["paths"],
            predictions=(step.keywords["paths"].predictions[0], changed),
            metrics=metrics,
            manifest=manifest,
        )
    )

    assert code is ExitCode.REFUSED
    assert "predictions_sha256" in caplog.text
    assert not metrics.exists()
    assert not manifest.exists()


def _train_second_fold(step: partial[ExitCode]) -> None:
    paths = step.keywords["paths"]
    root = paths.predictions.parent
    assert (
        step(
            fold=1,
            paths=replace(
                paths,
                model=root / "model-1",
                predictions=root / "predictions-1.parquet",
                manifest=root / "run_manifest-1.json",
            ),
        )
        is ExitCode.OK
    )


def _guard_replacements(
    paths: object, inputs: Mapping[str, Path]
) -> dict[str, Path | tuple[Path, ...]]:
    replacements: dict[str, Path | tuple[Path, ...]] = dict(inputs)
    for name, value in inputs.items():
        original = getattr(paths, name)
        if not isinstance(original, tuple):
            continue
        replacements[name] = (*original[:-1], value)
        for path in original[:-1]:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"not parquet")
            mark_synthetic(path.parent)
    return replacements
