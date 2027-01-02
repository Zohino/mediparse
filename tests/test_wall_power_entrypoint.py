"""Nástroj kontroly wattmetrem nad syntetickým uloženým modelem."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest

from mediparse.domain.wall_power import PowerPlan, WallPower
from mediparse.entrypoints import wall_power
from mediparse.entrypoints.cli import invoke
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.infrastructure.file_digest import DirectoryArtifact, file_sha256
from mediparse.infrastructure.run_manifest_file import load_run_manifest
from tests.inference_support import infer_model, train_model
from tests.support import (
    REPOSITORY_COST_MODEL,
    REPOSITORY_MEASUREMENT_PROTOCOL,
    REPOSITORY_SECTION_HEADERS,
    fixed_revision,
)

if TYPE_CHECKING:
    from pathlib import Path


SHORT_PLAN = PowerPlan(
    settle_seconds=0.0,
    readings=2,
    interval_seconds=0.01,
    repeats=1,
    batch_notes=512,
    seed=0,
)


def _paths(tmp_path: Path) -> wall_power.WallPowerPaths:
    trained = train_model(tmp_path)
    assert infer_model(trained, tmp_path) is ExitCode.OK
    return replace(
        wall_power.WallPowerPaths.by_convention(
            row="row", fold=0, device="cpu", data=tmp_path, results=tmp_path / "results"
        ),
        cohort=trained.notes,
        lemmas=trained.lemmas,
        model=trained.model,
        predictions=trained.predictions,
        training_manifest=trained.manifest,
        inference_manifest=tmp_path / "inference.manifest.json",
        protocol=REPOSITORY_MEASUREMENT_PROTOCOL,
        cost_model=REPOSITORY_COST_MODEL,
        lexicon=REPOSITORY_SECTION_HEADERS,
    )


def test_writes_synthetic_measurement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Krátký běh uloží odečty a původ skutečného syntetického klasifikátoru."""
    paths = _paths(tmp_path)
    meter = Mock(read=Mock(return_value=45.0))
    pause = Mock()
    require_device = Mock(side_effect=AssertionError("CPU nevyžaduje CUDA"))
    monkeypatch.setattr(wall_power, "require_device", require_device)
    code = wall_power.run(
        environ={"CUDA_VISIBLE_DEVICES": ""},
        paths=paths,
        device="cpu",
        row="row",
        fold=0,
        threads=12,
        revision=fixed_revision,
        meter=meter,
        pause=pause,
        plan=SHORT_PLAN,
    )
    assert code is ExitCode.OK
    assert paths.out == tmp_path / "results/wall_power/row-fold-0-cpu.json"
    result = WallPower.model_validate_json(paths.out.read_bytes())
    assert result.row_id == "row"
    assert result.fold == 0
    assert result.device == "cpu"
    assert result.threads == 6
    assert result.plan == SHORT_PLAN
    assert result.meter == "Solight DT26, ±2 %"
    assert result.training_manifest_sha256 == file_sha256(paths.training_manifest)
    assert result.model_files_sha256 == DirectoryArtifact(paths.model).sha256()
    assert result.predictions_sha256 == file_sha256(paths.predictions)
    assert result.decision_rule_sha256 == file_sha256(paths.protocol)
    assert result.cost_model_sha256 == file_sha256(paths.cost_model)
    assert len(result.idle) == 2
    assert len(result.load) == len(result.net) == 1
    assert all(
        window.watts == (45.0, 45.0) and window.gpu_joules is None
        for window in (*result.idle, *result.load)
    )
    assert result.deviation_ratio == pytest.approx(0.0)
    assert meter.read.call_count == 6
    require_device.assert_not_called()


@pytest.mark.parametrize(
    "arguments",
    [["row"], ["row", "--device", "tpu"], ["row", "--device", "cpu", "--fold", "-1"]],
)
def test_cli_rejects_invalid_arguments(
    arguments: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    """Zařízení je povinné, omezené na cpu/cuda a fold nezáporný."""
    assert invoke(wall_power._command, arguments) is ExitCode.REFUSED
    assert "Error" in capsys.readouterr().err


def test_cli_forwards_options(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Příkaz předá explicitní zařízení, fold a kořeny cest do běhu."""
    run = Mock(return_value=ExitCode.OK)
    monkeypatch.setattr(wall_power, "run", run)
    assert (
        invoke(
            wall_power._command,
            [
                "en-networks",
                "--device",
                "cuda",
                "--fold",
                "2",
                "--data",
                str(tmp_path / "private"),
                "--results",
                str(tmp_path / "public"),
            ],
        )
        is ExitCode.OK
    )
    assert run.call_args.kwargs["row"] == "en-networks"
    assert run.call_args.kwargs["device"] == "cuda"
    assert run.call_args.kwargs["fold"] == 2
    assert (
        run.call_args.kwargs["paths"].model
        == tmp_path / "private/model-en-networks-fold-2"
    )
    assert (
        run.call_args.kwargs["paths"].out
        == tmp_path / "public/wall_power/en-networks-fold-2-cuda.json"
    )


def test_cuda_device_is_passed_to_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Composition root vyžaduje CUDA a předá ji zdroji modelu i use casu."""
    paths = _paths(tmp_path)
    require, source, step = Mock(), Mock(), Mock()
    monkeypatch.setattr(wall_power, "row_device", Mock(return_value="cuda"))
    monkeypatch.setattr(wall_power, "require_device", require)
    monkeypatch.setattr(wall_power, "BranchModelDirectory", source)
    monkeypatch.setattr(wall_power, "WallPowerRun", step)
    assert (
        wall_power.run(
            environ={},
            paths=paths,
            device="cuda",
            row="row",
            fold=0,
            threads=6,
            revision=fixed_revision,
            meter=Mock(),
            pause=Mock(),
            plan=SHORT_PLAN,
        )
        is ExitCode.OK
    )
    require.assert_called_once_with("cuda")
    source.assert_called_once_with(paths.model, device="cuda")
    assert step.call_args.kwargs["device"] == "cuda"
    assert step.call_args.kwargs["model"] is source.return_value
    step.return_value.run.assert_called_once_with()


@pytest.mark.parametrize(
    ("row", "fold", "field"), [("other", 0, "row_id"), ("row", 1, "fold")]
)
def test_wrong_fold_identity_is_refused(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    row: str,
    fold: int,
    field: str,
) -> None:
    """Cizí řádek či fold se odmítne před odečty a zápisem výsledku."""
    paths = _paths(tmp_path)
    meter = Mock()
    assert (
        wall_power.run(
            environ={},
            paths=paths,
            device="cpu",
            row=row,
            fold=fold,
            threads=6,
            revision=fixed_revision,
            meter=meter,
            pause=Mock(),
            plan=SHORT_PLAN,
        )
        is ExitCode.REFUSED
    )
    assert field in caplog.text
    meter.read.assert_not_called()
    assert not paths.out.exists()


def test_cpu_winner_refuses_cuda(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Klasika na CUDA se odmítne podle společného výběru zařízení před odečty."""
    paths = _paths(tmp_path)
    selected, step, meter = Mock(return_value="cpu"), Mock(), Mock()
    monkeypatch.setattr(wall_power, "row_device", selected)
    monkeypatch.setattr(wall_power, "require_device", Mock())
    monkeypatch.setattr(wall_power, "WallPowerRun", step)
    assert (
        wall_power.run(
            environ={},
            paths=paths,
            device="cuda",
            row="row",
            fold=0,
            threads=6,
            revision=fixed_revision,
            meter=meter,
            pause=Mock(),
            plan=SHORT_PLAN,
        )
        is ExitCode.REFUSED
    )
    selected.assert_called_once_with(
        "config/matrix.json", "row", "config/training.json"
    )
    assert "na GPU" in caplog.text
    meter.read.assert_not_called()
    step.assert_not_called()
    assert not paths.out.exists()


def test_network_cpu_measurement_is_allowed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Doplňkové měření sítě na CPU zůstává přípustné."""
    paths = _paths(tmp_path)
    training = load_run_manifest(paths.training_manifest).model_copy(
        update={"stage": "networks"}
    )
    paths.training_manifest.write_text(training.model_dump_json(), encoding="utf-8")
    selected, step = Mock(), Mock()
    monkeypatch.setattr(wall_power, "row_device", selected)
    monkeypatch.setattr(wall_power, "WallPowerRun", step)
    assert (
        wall_power.run(
            environ={},
            paths=paths,
            device="cpu",
            row="row",
            fold=0,
            threads=6,
            revision=fixed_revision,
            meter=Mock(),
            pause=Mock(),
            plan=SHORT_PLAN,
        )
        is ExitCode.OK
    )
    selected.assert_not_called()
    assert step.call_args.kwargs["device"] == "cpu"


def test_lemmatized_training_is_refused(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Wattmetr odmítne lemmata, protože jejich přípravu neměří."""
    paths = _paths(tmp_path)
    training = load_run_manifest(paths.training_manifest)
    training = training.model_copy(
        update={
            "input": training.input.model_copy(update={"lemmatized": True}),
            "lemmas_sha256": "a" * 64,
        }
    )
    paths.training_manifest.write_text(training.model_dump_json(), encoding="utf-8")
    meter = Mock()
    assert (
        wall_power.run(
            environ={},
            paths=paths,
            device="cpu",
            row="row",
            fold=0,
            threads=6,
            revision=fixed_revision,
            meter=meter,
            pause=Mock(),
            plan=SHORT_PLAN,
        )
        is ExitCode.REFUSED
    )
    assert "lemmas_sha256" in caplog.text
    meter.read.assert_not_called()
