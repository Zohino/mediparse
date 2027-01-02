"""Syntetický průchod doladěním a odmítnutí cizího předkola."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from mediparse.domain.language import Language
from mediparse.domain.model_input import TextForm
from mediparse.domain.run_manifest import StageRefinementManifest, StageTuningManifest
from mediparse.entrypoints import stage_composition, stage_refinement
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.entrypoints.stage_composition import StageProcess
from mediparse.infrastructure.note_table import ParquetNoteTable
from mediparse.infrastructure.stage_trials_table import read_trial_records
from tests.corpus_support import write_lemma_manifest
from tests.screening_support import SHARED
from tests.stage_entrypoint_support import refinement_paths
from tests.stage_support import StepClock
from tests.support import (
    fixed_revision,
)


def _run(paths: stage_refinement.StageRefinementPaths) -> ExitCode:
    return stage_refinement.run(
        process=StageProcess(
            environ={"CODEX_THREAD_ID": "test"},
            revision=fixed_revision,
            clock=StepClock(),
        ),
        paths=paths,
    )


def test_refinement_uses_widened_space_budget_sampler_and_lineage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rozšíření se projeví v návrzích, rozpočet i sampler pocházejí z doladění."""
    paths = refinement_paths(tmp_path)
    checkpoint_key = Mock(wraps=stage_refinement.checkpoint_key)
    monkeypatch.setattr(stage_refinement, "checkpoint_key", checkpoint_key)
    assert _run(paths) is ExitCode.OK
    manifest = StageRefinementManifest.model_validate_json(paths.manifest.read_bytes())
    assert checkpoint_key.call_args.kwargs["extra"] == (
        paths.refinement,
        paths.matrix,
        paths.stage_results,
        paths.stage_manifest,
    )
    assert checkpoint_key.call_args.args[3] == manifest.environment.packages
    records = read_trial_records(paths.out)
    assert manifest.completed_trials == manifest.tuning_trials + 1 == 7
    assert manifest.winner_branch == "r1/linear_svm"
    assert any(
        isinstance(r.params["linear_svm.C"], float) and r.params["linear_svm.C"] > 0.51
        for r in records[2:]
    )
    assert (
        manifest.sampler
        == "optuna.samplers.TPESampler(n_startup_trials=2, multivariate=True, group=True, constant_liar=True)"
    )
    assert manifest.random_startup_trials == 1
    for field, path in (
        ("dataset_sha256", paths.corpus.cohort),
        ("stage_config_sha256", paths.config),
        ("refinement_config_sha256", paths.refinement),
        ("matrix_sha256", paths.matrix),
        ("stage_results_sha256", paths.stage_results),
        ("stage_manifest_sha256", paths.stage_manifest),
        ("results_sha256", paths.out),
        ("predictions_sha256", paths.predictions),
    ):
        assert getattr(manifest, field) == hashlib.sha256(path.read_bytes()).hexdigest()
    assert manifest.split_sha256 == SHARED.split.sha256()
    assert manifest.folds == 2
    assert manifest.development_notes == 200
    assert [r.default for r in records] == [
        True,
        True,
        False,
        False,
        False,
        False,
        False,
    ]
    assert manifest.best_params == records[manifest.best_trial].params
    assert manifest.best_macro_f1 == max(r.value for r in records)
    with pytest.raises(ValidationError, match="vítězn"):
        type(manifest).model_validate(
            manifest.model_dump() | {"best_params": dict(manifest.candidates[1].params)}
        )
    before = paths.out.read_bytes(), paths.predictions.read_bytes()
    assert _run(paths) is ExitCode.OK
    assert before == (paths.out.read_bytes(), paths.predictions.read_bytes())


@pytest.mark.parametrize(
    "field",
    [
        "results_sha256",
        "config_sha256",
        "dataset_sha256",
        "split_sha256",
        "text_normalization",
        "diagnostic_strip",
        "best_trial",
    ],
)
def test_refinement_refuses_foreign_screening_before_outputs(
    tmp_path: Path,
    field: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Každá neshoda předkola zabrání fitu i vzniku výstupů."""
    paths = refinement_paths(tmp_path)
    if field == "text_normalization":
        candidates = tmp_path / "candidates.json"
        data = json.loads(paths.corpus.candidates.read_text(encoding="utf-8"))
        data["candidates"]["diabetes"]["acronyms_en"].append("SYNTHETIC")
        candidates.write_text(json.dumps(data), encoding="utf-8")
        paths = replace(paths, corpus=replace(paths.corpus, candidates=candidates))
    else:
        manifest = json.loads(paths.stage_manifest.read_text(encoding="utf-8"))
        if field == "diagnostic_strip":
            manifest[field] = {"sections": ["diagnosis"], "lexicon_sha256": "f" * 64}
        else:
            manifest[field] = 999 if field == "best_trial" else "f" * 64
        paths.stage_manifest.write_text(json.dumps(manifest), encoding="utf-8")
    scorer = Mock()
    monkeypatch.setattr(stage_composition, "SklearnStageScorer", scorer)
    assert _run(paths) is ExitCode.REFUSED
    assert f"Manifest předkola neodpovídá vstupům doladění: {field}." in caplog.text
    scorer.assert_not_called()
    assert not any(
        p.exists()
        for p in (
            paths.out,
            paths.predictions,
            paths.manifest,
            paths.checkpoint,
            paths.out.parent,
        )
    )


@pytest.mark.parametrize("case", ["invalid_widening", "empty_bounds", "budget"])
def test_refinement_refuses_invalid_study_before_scoring(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    case: str,
) -> None:
    """Chybný prostor i rozpočet se odmítnou ještě před prvním bodem kontroly."""
    paths = refinement_paths(tmp_path)
    if case == "budget":
        data = json.loads(paths.matrix.read_text(encoding="utf-8"))
        data["tuning_trials"] = 1
        paths.matrix.write_text(json.dumps(data), encoding="utf-8")
    else:
        data = json.loads(paths.refinement.read_text(encoding="utf-8"))
        data["widened"] = {
            "linear_svm.C": {"low": 1.0} if case == "invalid_widening" else {}
        }
        paths.refinement.write_text(json.dumps(data), encoding="utf-8")
    scorer = Mock()
    scorer.score_folds.side_effect = AssertionError("Neplatná studie nesmí fitovat.")
    monkeypatch.setattr(
        stage_composition, "SklearnStageScorer", Mock(return_value=scorer)
    )
    assert _run(paths) is ExitCode.REFUSED
    if case == "invalid_widening":
        assert f"Config doladění {paths.refinement}: " in caplog.text
    if case == "budget":
        assert "Config větve doladění není platný" in caplog.text
    scorer.score_folds.assert_not_called()
    assert not any(
        p.exists()
        for p in (
            paths.out,
            paths.predictions,
            paths.manifest,
            paths.checkpoint,
            paths.out.parent,
        )
    )


@pytest.mark.parametrize(
    "options",
    [
        [],
        ["--data", "D", "--results", "R"],
        ["--data", "D", "--results", "R", "--language", "cs", "--text-form", "lemmas"],
        ["--data", "D", "--results", "R", "--scratch", "S", "--jobs", "4"],
    ],
)
def test_main_conventional_paths(
    monkeypatch: pytest.MonkeyPatch, options: list[str]
) -> None:
    """Celé CLI předá cesty podle nezávislého orákula briefu."""
    monkeypatch.setattr(
        "sys.argv", ["mediparse-stage-refinement", "networks", *options]
    )
    run = Mock(return_value=ExitCode.OK)
    monkeypatch.setattr(stage_refinement, "run", run)
    assert stage_refinement.main() is ExitCode.OK
    paths = run.call_args.kwargs["paths"]
    expected = {
        "corpus.cohort": "D/cohort.parquet",
        "corpus.split": "D/splits.parquet",
        "corpus.candidates": "config/diagnosis_candidates.json",
        "corpus.lexicon": "config/section_headers.json",
        "config": "config/stage_networks.json",
        "out": "R/refinement/networks_trials.parquet",
        "predictions": "D/refinement/networks_trial_predictions.parquet",
        "checkpoint": "D/refinement/networks_checkpoint",
        "manifest": "R/refinement/networks_manifest.json",
        "embeddings": "D/screening/embeddings",
        "scratch": "D/refinement/scratch",
        "stage_results": "R/screening/networks_trials.parquet",
        "stage_manifest": "R/screening/networks_trials_manifest.json",
        "refinement": "config/refinement.json",
        "matrix": "config/matrix.json",
    }
    if "--language" in options:
        expected.update({
            "corpus.cohort": "D/cohort-cs.parquet",
            "corpus.lemmas": "D/lemmas-cs.parquet",
            "corpus.translation": "R/translation/cohort.json",
            "corpus.lemmatization": "R/lemmatization/cs.json",
            "out": "R/refinement/cs-lemmas/networks_trials.parquet",
            "predictions": "D/refinement/cs-lemmas/networks_trial_predictions.parquet",
            "checkpoint": "D/refinement/cs-lemmas/networks_checkpoint",
            "manifest": "R/refinement/cs-lemmas/networks_manifest.json",
            "scratch": "D/refinement/cs-lemmas/scratch",
        })
    else:
        assert paths.corpus.translation is None
    for name, template in expected.items():
        value = template
        owner, field = (
            (paths.corpus, name.split(".")[1])
            if name.startswith("corpus.")
            else (paths, name)
        )
        if not options:
            value = value.replace("D/", "resources/mimic/").replace("R/", "results/")
        if name == "scratch" and "--scratch" in options:
            value = "S"
        assert getattr(owner, field) == Path(value)
    assert run.call_args.kwargs["jobs"] == (4 if "--jobs" in options else 3)


@pytest.mark.parametrize(
    "args",
    [
        ["classical", "--data", "results/x"],
        ["classical", "--data", "results/x", "--results", "R"],
        ["classical", "--data", "D", "--results", "D/refinement", "--scratch", "S"],
        ["classical", "--data", "R/x", "--results", "R"],
        ["classical", "--scratch", "results/tmp"],
        ["../x"],
        ["classical/../x"],
        ["Classical"],
        ["a.b"],
    ],
)
def test_main_refuses_public_private_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, args: list[str]
) -> None:
    """Odmítnutí před run nevytvoří soubor ani adresář."""
    monkeypatch.chdir(tmp_path)
    run = Mock()
    monkeypatch.setattr(stage_refinement, "run", run)
    monkeypatch.setattr("sys.argv", ["mediparse-stage-refinement", *args])
    assert stage_refinement.main() is ExitCode.REFUSED
    run.assert_not_called()
    assert not list(tmp_path.iterdir())


def test_main_refuses_blocked_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Stráž CLI odmítne korpus v blokovaném prostředí bez zápisu."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CODEX_THREAD_ID", "test")
    monkeypatch.setattr("sys.argv", ["mediparse-stage-refinement", "classical"])
    assert stage_refinement.main() is ExitCode.REFUSED
    assert "resources/mimic neobsahuje synthetic.json" in caplog.text
    assert not list(tmp_path.iterdir())


def test_main_refuses_invalid_jobs(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Rozsah jobs odmítne nulu ještě před během."""
    monkeypatch.setattr("sys.argv", ["command", "classical", "--jobs", "0"])
    assert stage_refinement.main() is ExitCode.REFUSED
    assert "--jobs" in capsys.readouterr().err


def test_main_refuses_missing_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Neexistující stupeň uvede jméno chybějícího configu."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(stage_refinement, "check_inputs_access", lambda *_args: None)
    monkeypatch.setattr("sys.argv", ["command", "nope"])
    assert stage_refinement.main() is ExitCode.REFUSED
    assert "config/stage_nope.json" in caplog.text


@pytest.mark.parametrize("strip_diagnostic_sections", [False, True])
def test_refinement_preserves_diagnostic_strip(
    tmp_path: Path, *, strip_diagnostic_sections: bool
) -> None:
    """Doladění zachovává strip i otisk lexikonu ověřeného předkola."""
    paths = refinement_paths(
        tmp_path, strip_diagnostic_sections=strip_diagnostic_sections
    )
    assert _run(paths) is ExitCode.OK
    manifest = StageRefinementManifest.model_validate_json(paths.manifest.read_bytes())
    screening = StageTuningManifest.model_validate_json(
        paths.stage_manifest.read_bytes()
    )
    assert manifest.diagnostic_strip == screening.diagnostic_strip
    if strip_diagnostic_sections:
        assert manifest.diagnostic_strip is not None
        assert (
            manifest.diagnostic_strip.lexicon_sha256
            == hashlib.sha256(paths.corpus.lexicon.read_bytes()).hexdigest()
        )
    else:
        assert manifest.diagnostic_strip is None


@pytest.mark.parametrize(
    "changed",
    [None, "split_sha256", "config_sha256", "results_sha256", "source_sha256"],
)
def test_czech_refinement_uses_lemmas_and_english_screening(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    changed: str | None,
) -> None:
    """České doladění čte rozlišující lemmata a zachovává provenanci předkola."""
    paths = refinement_paths(tmp_path)
    original = paths.corpus.cohort
    corpus = replace(
        paths.corpus,
        cohort=tmp_path / "cohort-cs.parquet",
        lemmas=tmp_path / "lemmas-cs.parquet",
        lemmatization=tmp_path / "cs.json",
    )
    notes = tuple(
        replace(note, language=Language.CS)
        for note in ParquetNoteTable(original).read()
    )
    ParquetNoteTable(corpus.cohort).write([
        replace(note, text="zpráva") for note in notes
    ])
    ParquetNoteTable(corpus.lemmas).write(notes)
    write_lemma_manifest(
        tmp_path / "cs.json",
        original if changed == "source_sha256" else corpus.cohort,
        corpus.lemmas,
        Language.CS,
    )
    paths = replace(
        paths, language=Language.CS, text_form=TextForm.LEMMAS, corpus=corpus
    )
    if changed in {"split_sha256", "config_sha256", "results_sha256"}:
        body = json.loads(paths.stage_manifest.read_bytes())
        body[changed] = "f" * 64
        paths.stage_manifest.write_text(json.dumps(body), encoding="utf-8")
    checkpoint_key = Mock(wraps=stage_refinement.checkpoint_key)
    monkeypatch.setattr(stage_refinement, "checkpoint_key", checkpoint_key)
    if changed is not None:
        assert _run(paths) is ExitCode.REFUSED
        assert changed in caplog.text
        assert not any(
            path.exists()
            for path in (paths.out, paths.predictions, paths.manifest, paths.checkpoint)
        )
        return
    assert _run(paths) is ExitCode.OK
    manifest = StageRefinementManifest.model_validate_json(paths.manifest.read_bytes())
    assert manifest.language is Language.CS
    assert (
        manifest.lemmas_sha256 == hashlib.sha256(corpus.lemmas.read_bytes()).hexdigest()
    )
    assert (
        manifest.dataset_sha256
        == hashlib.sha256(corpus.cohort.read_bytes()).hexdigest()
    )
    assert set(manifest.text_preprocessing.values()) == {"none"}
    assert all(value is None for value in manifest.text_normalization.values())
    assert manifest.completed_trials == 7
    assert manifest.best_macro_f1 > 0.9
    assert corpus.lemmas in checkpoint_key.call_args.kwargs["extra"]
