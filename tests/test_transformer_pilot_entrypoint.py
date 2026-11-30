"""Syntetický průchod pilotem, přístupová stráž a manifest."""

from __future__ import annotations

import hashlib
import logging
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pyarrow.parquet as pq
import pytest

import mediparse.entrypoints.model_corpus as corpus_module
from mediparse.domain.run_manifest import TransformerPilotManifest
from mediparse.entrypoints import transformer_pilot
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.infrastructure import package_versions
from mediparse.infrastructure.note_table import ParquetNoteTable
from mediparse.infrastructure.split_table import ParquetSplitTable
from mediparse.infrastructure.synthetic_marker import MARKER_NAME
from mediparse.infrastructure.transformer_pilot_table import PILOT_SCHEMA
from tests.pilot_support import Source, Trainer, corpus, pilot_config
from tests.stage_support import StepClock
from tests.support import fixed_revision, logged, mark_synthetic, repository_corpus


def _paths(
    root: Path, *, strip: bool = False
) -> transformer_pilot.TransformerPilotPaths:
    cohort, split, config = (
        root / name for name in ("cohort.parquet", "split.parquet", "config.json")
    )
    ParquetNoteTable(cohort).write(corpus())
    ParquetSplitTable(split).write(Source().read())
    config.write_text(
        pilot_config()
        .model_copy(update={"strip_diagnostic_sections": strip})
        .model_dump_json(),
        encoding="utf-8",
    )
    mark_synthetic(root)
    return transformer_pilot.TransformerPilotPaths(
        corpus=repository_corpus(cohort, split),
        config=config,
        out=root / "out/pilot.parquet",
        manifest=root / "out/manifest.json",
    )


def _run(paths: transformer_pilot.TransformerPilotPaths) -> tuple[ExitCode, Mock]:
    factory = Mock(return_value=Trainer())
    code = transformer_pilot.run(
        environ={"CODEX_THREAD_ID": "test"},
        paths=paths,
        revision=fixed_revision,
        clock=StepClock(),
        trainer_factory=factory,
    )
    return code, factory


@pytest.mark.parametrize("strip", [False, True])
def test_end_to_end_manifest_preserves_diagnostic_strip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    *,
    strip: bool,
) -> None:
    """Parquet obsahuje jen agregáty a manifest skutečné otisky i volbu stripu."""
    caplog.set_level(logging.INFO, logger="mediparse.application.transformer_pilot")
    paths = _paths(tmp_path, strip=strip)
    monkeypatch.setattr(transformer_pilot, "require_device", lambda _device: None)
    monkeypatch.setattr(
        package_versions,
        "installed_versions",
        lambda packages: dict.fromkeys(packages, "test"),
    )
    loader = Mock(wraps=corpus_module.model_corpus)
    monkeypatch.setattr(corpus_module, "model_corpus", loader)
    code, factory = _run(paths)
    assert code is ExitCode.OK
    factory.assert_called_once_with(0)
    assert logged(caplog, "mediparse.application.transformer_pilot") == [
        "Pilot run0: 3 epoch, macro-F1 0.8000, 6.0 s.",
        "Pilot run1: 3 epoch, macro-F1 0.8000, 6.0 s.",
    ]
    assert loader.call_args.kwargs["strip_diagnostic_sections"] is strip
    table = pq.read_table(paths.out)
    assert table.schema == PILOT_SCHEMA
    assert pq.read_metadata(paths.out).row_group(0).column(0).compression == "ZSTD"
    assert table.num_rows == 6
    assert all(row["macro_f1"] == pytest.approx(0.8) for row in table.to_pylist())
    manifest = TransformerPilotManifest.model_validate_json(paths.manifest.read_bytes())
    assert (
        len({
            path.read_bytes() for path in (paths.out, paths.config, paths.corpus.cohort)
        })
        == 3
    )
    for field, path in (
        ("results_sha256", paths.out),
        ("config_sha256", paths.config),
        ("dataset_sha256", paths.corpus.cohort),
    ):
        assert getattr(manifest, field) == hashlib.sha256(path.read_bytes()).hexdigest()
    assert "runs" not in manifest.model_dump()
    assert manifest.encoders == tuple(run.encoder for run in pilot_config().runs)
    assert manifest.split_sha256 == Source().read().split.sha256()
    assert manifest.environment.source == fixed_revision()
    assert set(manifest.environment.packages) >= {
        "torch",
        "transformers",
        "tokenizers",
        "python",
    }
    if strip:
        assert manifest.diagnostic_strip is not None
        assert (
            manifest.diagnostic_strip.lexicon_sha256
            == hashlib.sha256(paths.corpus.lexicon.read_bytes()).hexdigest()
        )
    else:
        assert manifest.diagnostic_strip is None


def test_access_is_refused_before_reading(tmp_path: Path) -> None:
    """Blokující prostředí odmítne neoznačený korpus bez výstupů."""
    paths = _paths(tmp_path)
    (tmp_path / MARKER_NAME).unlink()
    code, _ = _run(paths)
    assert code is ExitCode.REFUSED
    assert not paths.out.exists()
    assert not paths.manifest.exists()


def test_missing_torch_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Chybějící torch se odmítne před čtením kohorty a před zjištěním verzí."""
    paths = _paths(tmp_path)
    monkeypatch.setitem(sys.modules, "torch", None)
    paths = replace(
        paths, corpus=replace(paths.corpus, cohort=tmp_path / "missing.parquet")
    )
    packages, reader = Mock(), Mock()
    monkeypatch.setattr(package_versions, "installed_versions", packages)
    monkeypatch.setattr(corpus_module, "model_corpus", reader)
    code, _ = _run(paths)
    assert code is ExitCode.REFUSED
    assert "spusť příkaz v prostředí pixi -e gpu" in caplog.text
    packages.assert_not_called()
    reader.assert_not_called()
    assert not paths.out.exists()


@pytest.mark.parametrize("options", [[], ["--data", "D", "--results", "R"]])
def test_main_conventional_paths(
    monkeypatch: pytest.MonkeyPatch, options: list[str]
) -> None:
    """Celé CLI předá cesty podle nezávislého orákula briefu."""
    monkeypatch.setattr("sys.argv", ["mediparse-transformer-pilot", *options])
    run = Mock(return_value=ExitCode.OK)
    monkeypatch.setattr(transformer_pilot, "run", run)
    assert transformer_pilot.main() is ExitCode.OK
    paths = run.call_args.kwargs["paths"]
    expected = {
        "corpus.cohort": "D/cohort.parquet",
        "corpus.split": "D/splits.parquet",
        "corpus.candidates": "config/diagnosis_candidates.json",
        "corpus.lexicon": "config/section_headers.json",
        "config": "config/transformer_pilot.json",
        "out": "R/pilot/transformer_pilot.parquet",
        "manifest": "R/pilot/transformer_pilot_manifest.json",
    }
    for name, template in expected.items():
        value = template
        owner, field = (
            (paths.corpus, name.split(".")[1])
            if name.startswith("corpus.")
            else (paths, name)
        )
        if not options:
            value = value.replace("D/", "resources/mimic/").replace("R/", "results/")
        assert getattr(owner, field) == Path(value)


@pytest.mark.parametrize(
    "args",
    [
        ["--data", "results/x"],
        ["--data", "R/x", "--results", "R"],
        ["--data", "results/x", "--results", "R"],
        ["--data", "D/x", "--results", "D"],
    ],
)
def test_main_refuses_public_private_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, args: list[str]
) -> None:
    """Odmítnutí před run nevytvoří soubor ani adresář."""
    monkeypatch.chdir(tmp_path)
    run = Mock()
    monkeypatch.setattr(transformer_pilot, "run", run)
    monkeypatch.setattr("sys.argv", ["mediparse-transformer-pilot", *args])
    assert transformer_pilot.main() is ExitCode.REFUSED
    run.assert_not_called()
    assert not list(tmp_path.iterdir())


def test_main_refuses_blocked_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Stráž CLI odmítne korpus v blokovaném prostředí bez zápisu."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CODEX_THREAD_ID", "test")
    monkeypatch.setattr("sys.argv", ["mediparse-transformer-pilot"])
    assert transformer_pilot.main() is ExitCode.REFUSED
    assert "resources/mimic neobsahuje synthetic.json" in caplog.text
    assert not list(tmp_path.iterdir())
