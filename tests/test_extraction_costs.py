"""Ruční orákula měřených cest, původu a veřejných nákladů."""

from __future__ import annotations

import hashlib
import json
import logging
from contextlib import nullcontext
from dataclasses import fields
from itertools import count
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest

from mediparse.application.extraction_costs import ExtractionPath
from mediparse.domain.costs import GpuMeasurement
from mediparse.domain.gazetteer_search import GazetteerSearch
from mediparse.domain.mention_span import MentionSpan
from mediparse.domain.model_mentions import MentionManifest, MentionType, ModelMention
from mediparse.entrypoints import extraction_costs
from mediparse.entrypoints.entity_extraction import (
    ExtractionConfigPaths,
    load_slot_rules,
)
from mediparse.entrypoints.entity_extraction import run as extract
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.infrastructure.file_digest import file_sha256
from mediparse.infrastructure.json_file import JsonModelFile
from mediparse.infrastructure.ner_config import load_ner_config
from mediparse.infrastructure.note_texts_parquet import NoteTextTable
from tests.manifest_support import training_manifest
from tests.mention_support import ENVIRONMENT
from tests.note_slots_support import NOTES, SLOTS, extraction_paths
from tests.support import REPOSITORY, REPOSITORY_MEASUREMENT_PROTOCOL, fixed_revision

if TYPE_CHECKING:
    from pathlib import Path

    from mediparse.domain.representation import Device


@pytest.mark.parametrize("model", [None, "found", "empty"])
def test_measured_path_gives_published_slots(tmp_path: Path, model: str | None) -> None:
    """Pravidla vrátí ruční řádky S76, model nejistou COPD nebo nic."""
    rules = load_slot_rules(extraction_paths(tmp_path))
    tagger = (
        None
        if model is None
        else Mock(
            tag=Mock(
                side_effect=lambda texts: [
                    (ModelMention(MentionSpan(9, 13), MentionType.PROBLEM),)
                    if model == "found"
                    else ()
                    for _ in texts
                ]
            )
        )
    )
    path = ExtractionPath(rules, GazetteerSearch(rules.gazetteer), tagger)
    slots = path.slots(
        NOTES if model is None else [("synthetic-note-c", "Possible COPD.")]
    )
    assert [
        (
            slot.note_id,
            slot.category,
            slot.entity.entity_class,
            slot.entity.key,
            slot.status,
            slot.selected,
        )
        for slot in slots
    ] == (
        SLOTS
        if model is None
        else [("synthetic-note-c", "diagnoses", "diagnoses", "copd", "uncertain", True)]
        if model == "found"
        else []
    )
    if tagger is not None:
        tagger.reset_mock()
        path.slots([
            (f"synthetic-note-{index}", "Possible COPD.") for index in range(21)
        ])
        assert [len(call.args[0]) for call in tagger.tag.call_args_list] == [20, 1]


def _paths(
    tmp_path: Path, method: str = "rules"
) -> extraction_costs.ExtractionCostsPaths:
    source = extraction_paths(tmp_path)
    NoteTextTable(source.cohort).write(NOTES)
    assert extract(paths=source, environ={}, revision=fixed_revision) is ExitCode.OK
    return extraction_costs.ExtractionCostsPaths(
        **{
            field.name: getattr(source, field.name)
            for field in fields(ExtractionConfigPaths)
        },
        cohort=source.cohort,
        slots_manifest=source.manifest,
        protocol=REPOSITORY_MEASUREMENT_PROTOCOL,
        costs=tmp_path / "costs.json",
        ner_config=REPOSITORY / "config/ner_models.json" if method != "rules" else None,
        mentions_manifest=tmp_path / "mentions.json" if method != "rules" else None,
    )


def _run(
    paths: extraction_costs.ExtractionCostsPaths,
    *,
    method: str = "rules",
    device: Device = "cpu",
) -> ExitCode:
    times = count(0, 30)
    return extraction_costs.run(
        paths=paths,
        method=method,
        device=device,
        threads=100,
        environ={},
        revision=fixed_revision,
        clock=Mock(now=lambda: float(next(times))),
        package_energy=Mock(read_joules=Mock(side_effect=[1000.0, 1090.0])),
        cuda_visible_devices=None,
        cuda_device_order=None,
    )


@pytest.fixture
def measurement_adapters(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Nahradí hardware a váhy bez závislosti na dostupnosti GPU.

    Returns:
        Odložený loader pro kontrolu odmítnutí před načtením.
    """
    observed = SimpleNamespace(
        hardware=training_manifest().hardware,
        measurement=lambda: GpuMeasurement(seconds=60.0, devices=()),
    )
    monkeypatch.setattr(
        extraction_costs,
        "MonitoredHardware",
        lambda *_: Mock(observe=lambda: nullcontext(observed)),
    )
    monkeypatch.setattr(
        extraction_costs,
        "InstalledEnvironment",
        lambda *_: Mock(capture=lambda: ENVIRONMENT),
    )
    loader = Mock(return_value=Mock(tag=lambda texts: [() for _ in texts]))
    monkeypatch.setattr(extraction_costs, "prepare_tagger", Mock(return_value=loader))
    return loader


def test_entrypoint_records_costs_and_provenance(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    measurement_adapters: Mock,
) -> None:
    """Dva průchody po 30 s změří osm zpráv a nezveřejní text ani ID."""
    paths = _paths(tmp_path)
    with caplog.at_level(logging.INFO):
        assert _run(paths) is ExitCode.OK
    record = json.loads(paths.costs.read_bytes())
    assert record["latency"]["samples"] == 4
    assert record["batch"]["notes"] == 8
    assert record["batch"]["seconds"] == 60
    assert record["threads"] == 6
    assert record["minimum_window_seconds"] == 60
    assert record["notes_per_batch"] is None
    assert record["sentence_batch"] is None
    assert record["mentions_manifest_sha256"] is None
    for name in ("cohort", "protocol", "slots_manifest"):
        assert (
            record[f"{name}_sha256"]
            == hashlib.sha256(getattr(paths, name).read_bytes()).hexdigest()
        )
    assert record["configs_sha256"] == {
        field.name: hashlib.sha256(getattr(paths, field.name).read_bytes()).hexdigest()
        for field in fields(ExtractionConfigPaths)
    }
    public = paths.costs.read_text() + caplog.text
    assert "synthetic-note-" not in public
    assert all(text not in public for _, text in NOTES)
    measurement_adapters.assert_not_called()


def _model_lineage(paths: extraction_costs.ExtractionCostsPaths, method: str) -> None:
    assert paths.ner_config is not None
    assert paths.mentions_manifest is not None
    config = load_ner_config(paths.ner_config)
    manifest = json.loads(paths.slots_manifest.read_bytes()) | {
        "mentions_sha256": "a" * 64
    }
    paths.slots_manifest.write_text(json.dumps(manifest))
    JsonModelFile(paths.mentions_manifest).write(
        MentionManifest(
            cohort_sha256=file_sha256(paths.cohort),
            config_sha256=file_sha256(paths.ner_config),
            mentions_sha256="a" * 64,
            model=config.models[method],
            sentences=config.sentences,
            environment=ENVIRONMENT,
            notes=4,
            shards=1,
            counts={},
        )
    )


@pytest.mark.parametrize(
    ("method", "field"),
    [
        ("rules", "cohort_sha256"),
        ("rules", "configs_sha256"),
        ("rules", "mentions_sha256"),
        ("stanza-i2b2", "model"),
        ("stanza-i2b2", "mentions_sha256"),
    ],
)
def test_foreign_lineage_is_refused(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    measurement_adapters: Mock,
    method: str,
    field: str,
) -> None:
    """Nesouhlasné pole je jediné v hlášce a váhy ani výstup nevzniknou."""
    paths = _paths(tmp_path, method)
    target = paths.slots_manifest
    if method != "rules":
        _model_lineage(paths, method)
        assert paths.mentions_manifest is not None
        target = paths.mentions_manifest
    record = json.loads(target.read_bytes())
    if field == "configs_sha256":
        record[field]["terms"] = "f" * 64
    elif field == "model":
        record[field]["revision"] = "f" * 40
    else:
        record[field] = "f" * 64
    target.write_text(json.dumps(record))
    assert _run(paths, method=method) is ExitCode.REFUSED
    assert caplog.messages[-1].endswith(f": {field}.")
    assert not paths.costs.exists()
    measurement_adapters.assert_not_called()


@pytest.mark.usefixtures("measurement_adapters")
def test_rules_cuda_is_refused(tmp_path: Path) -> None:
    """Pravidla nemají měření na GPU."""
    paths = _paths(tmp_path)
    assert _run(paths, device="cuda") is ExitCode.REFUSED
    assert not paths.costs.exists()


@pytest.mark.parametrize(
    ("method", "device", "sentences"),
    [
        ("stanza-i2b2", "cuda", 128),
        ("stanza-i2b2", "cpu", 128),
        ("clinical-mobilebert", "cuda", 128),
        ("clinical-mobilebert", "cpu", 32),
    ],
)
@pytest.mark.usefixtures("measurement_adapters")
def test_model_path_records_batches(
    tmp_path: Path,
    method: str,
    device: Device,
    sentences: int,
) -> None:
    """Sonda 1 určuje dávky 128 vět, jen transformer na CPU 32."""
    paths = _paths(tmp_path, method)
    _model_lineage(paths, method)
    assert _run(paths, method=method, device=device) is ExitCode.OK
    record = json.loads(paths.costs.read_bytes())
    assert record["device"] == device
    assert record["notes_per_batch"] == 20
    assert record["sentence_batch"] == sentences
    assert paths.mentions_manifest is not None
    assert (
        record["mentions_manifest_sha256"]
        == hashlib.sha256(paths.mentions_manifest.read_bytes()).hexdigest()
    )
