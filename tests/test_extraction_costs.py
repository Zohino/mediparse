"""Ruční orákula měřených cest, původu a veřejných nákladů."""

from __future__ import annotations

import hashlib
import json
import logging
from contextlib import nullcontext
from dataclasses import fields, replace
from itertools import count
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pyarrow.parquet as pq
import pytest

from mediparse.application.extraction_costs import ExtractionPath
from mediparse.domain.costs import (
    BatchThroughput,
    ColdStart,
    GpuMeasurement,
    Latency,
    LatencyPlan,
)
from mediparse.domain.extraction_costs import ExtractionCosts
from mediparse.domain.gazetteer_search import GazetteerSearch
from mediparse.domain.mention_span import MentionSpan
from mediparse.domain.model_mentions import MentionManifest, MentionType, ModelMention
from mediparse.entrypoints import extraction_costs, extraction_costs_table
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
from tests.manifest_support import gpu_usage, training_manifest
from tests.mention_support import ENVIRONMENT
from tests.note_slots_support import NOTES, SLOTS, extraction_paths
from tests.support import REPOSITORY, REPOSITORY_MEASUREMENT_PROTOCOL, fixed_revision

if TYPE_CHECKING:
    from mediparse.domain.representation import Device


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        (None, SLOTS),
        (
            "found",
            [("synthetic-note-c", "diagnoses", "diagnoses", "copd", "uncertain", True)],
        ),
        ("empty", []),
    ],
)
def test_measured_path_gives_published_slots(
    tmp_path: Path,
    model: str | None,
    expected: list[tuple],
) -> None:
    """Pravidla vrátí ruční řádky S76, model nejistou COPD nebo nic."""
    rules = load_slot_rules(extraction_paths(tmp_path))
    found = (
        (ModelMention(MentionSpan(9, 13), MentionType.PROBLEM),)
        if model == "found"
        else ()
    )
    tagger = (
        Mock(tag=Mock(side_effect=lambda texts: [found] * len(texts)))
        if model
        else None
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
    ] == expected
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
    loader = Mock(
        return_value=Mock(tag=Mock(side_effect=lambda texts: [() for _ in texts]))
    )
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
    assert record["single_note_sentence_batch"] is None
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
    public = paths.costs.read_text(encoding="utf-8") + caplog.text
    assert "synthetic-note-" not in public
    assert all(text not in public for _, text in NOTES)
    measurement_adapters.assert_not_called()
    assert "Extrakce neběží na referenčním stroji protokolu měření." in caplog.messages


def _model_lineage(paths: extraction_costs.ExtractionCostsPaths, method: str) -> None:
    assert paths.ner_config is not None
    assert paths.mentions_manifest is not None
    config = load_ner_config(paths.ner_config)
    manifest = json.loads(paths.slots_manifest.read_bytes()) | {
        "mentions_sha256": "a" * 64
    }
    paths.slots_manifest.write_text(json.dumps(manifest), encoding="utf-8")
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
        ("stanza-i2b2", "cohort_sha256"),
        ("stanza-i2b2", "config_sha256"),
        ("stanza-i2b2", "sentences"),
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
    elif field in {"model", "sentences"}:
        record[field]["revision"] = "f" * 40
    else:
        record[field] = "f" * 64
    target.write_text(json.dumps(record), encoding="utf-8")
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
    "case",
    [
        ("stanza-i2b2", "cuda", 128, 128),
        ("stanza-i2b2", "cpu", 128, 128),
        ("clinical-mobilebert", "cuda", 128, 32),
        ("clinical-mobilebert", "cpu", 32, 32),
    ],
)
def test_model_path_records_batches(
    tmp_path: Path,
    measurement_adapters: Mock,
    monkeypatch: pytest.MonkeyPatch,
    case: tuple[str, Device, int, int],
) -> None:
    """Dávky vět odpovídají sondám 1 a 7 a jednoprvkových volání je 15.

    Počet volání: 1 studený start + 10 zahřívacích volání + 4 latence.
    """
    method, device, sentences, single_note_sentences = case
    paths = _paths(tmp_path, method)
    _model_lineage(paths, method)
    prepare = Mock(return_value=measurement_adapters)
    monkeypatch.setattr(extraction_costs, "prepare_tagger", prepare)
    assert _run(paths, method=method, device=device) is ExitCode.OK
    record = json.loads(paths.costs.read_bytes())
    assert record["device"] == device
    assert record["notes_per_batch"] == 20
    assert record["sentence_batch"] == sentences
    assert record["single_note_sentence_batch"] == single_note_sentences
    assert prepare.call_args.kwargs == {
        "device": device,
        "sentence_batch": sentences,
        "single_note_sentence_batch": single_note_sentences,
    }
    assert (
        sum(
            len(call.args[0]) == 1
            for call in measurement_adapters.return_value.tag.call_args_list
        )
        == 15
    )
    assert paths.mentions_manifest is not None
    assert (
        record["mentions_manifest_sha256"]
        == hashlib.sha256(paths.mentions_manifest.read_bytes()).hexdigest()
    )


def _hand_costs() -> ExtractionCosts:
    gpu = GpuMeasurement(
        seconds=2.7,
        devices=(gpu_usage(energy=18.0),),
    )
    return ExtractionCosts(
        method="rules",
        device="cpu",
        threads=6,
        plan=LatencyPlan(warmup=0, samples=3, seed=0),
        minimum_window_seconds=2.0,
        notes_per_batch=None,
        sentence_batch=None,
        single_note_sentence_batch=None,
        cold_start=ColdStart(load_seconds=1.0, first_call_seconds=0.1, gpu=gpu),
        latency=Latency(samples=3, p50_seconds=0.1, p95_seconds=0.3),
        batch=BatchThroughput(notes=9, seconds=2.7, cpu_package_joules=90.0),
        gpu=gpu,
        hardware=training_manifest().hardware,
        environment=ENVIRONMENT,
        cohort_sha256="a" * 64,
        configs_sha256={"terms": "b" * 64},
        protocol_sha256="c" * 64,
        slots_manifest_sha256="d" * 64,
        mentions_manifest_sha256=None,
    )


def _table_inputs(tmp_path: Path) -> tuple[Path, Path]:
    measured = _hand_costs()
    paths = (tmp_path / "rules-cpu.json", tmp_path / "stanza-i2b2-cpu.json")
    JsonModelFile(paths[0]).write(measured)
    JsonModelFile(paths[1]).write(
        measured.model_copy(
            update={
                "method": "stanza-i2b2",
                "batch": measured.batch.model_copy(update={"cpu_package_joules": None}),
            }
        )
    )
    return paths


def test_cost_table_from_hand_values(tmp_path: Path) -> None:
    """(90 + 18) / 9 = 12 J; 12 / 3,6e6 * 7,0108 Kč, bez RAPL NULL."""
    paths = _table_inputs(tmp_path)
    output = tmp_path / "costs.parquet"
    assert (
        extraction_costs_table.run(
            costs=paths, cost_model=REPOSITORY / "config/cost_model.json", output=output
        )
        is ExitCode.OK
    )
    table = pq.read_table(output)
    first, missing = table.to_pylist()
    assert first["notes_per_second"] == pytest.approx(3.3333333333)
    assert first["joules_per_note"] == pytest.approx(12.0)
    assert first["cost_czk_per_note"] == pytest.approx(2.336933e-5)
    assert missing["joules_per_note"] is None
    assert missing["cost_czk_per_note"] is None
    assert [row["costs_sha256"] for row in table.to_pylist()] == [
        hashlib.sha256(path.read_bytes()).hexdigest() for path in paths
    ]
    assert (
        first["cost_model_sha256"]
        == hashlib.sha256(
            (REPOSITORY / "config/cost_model.json").read_bytes()
        ).hexdigest()
    )
    fixture = Path(__file__).parent / "fixtures/contracts/extraction_costs.parquet"
    assert table.schema == pq.read_schema(fixture)
    assert table.to_pylist() == pq.read_table(fixture).to_pylist()
    assert output.read_bytes() == fixture.read_bytes()


@pytest.mark.parametrize(
    "field",
    [
        "cohort_sha256",
        "configs_sha256",
        "protocol_sha256",
        "plan",
        "minimum_window_seconds",
        "hardware",
        "threads",
        "source",
    ],
)
def test_cost_table_refuses_different_conditions(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    field: str,
) -> None:
    """Tabulka nepřijme rozdílný původ ani podmínky měření."""
    paths = _table_inputs(tmp_path)
    record = json.loads(paths[1].read_bytes())
    if field == "configs_sha256":
        record[field]["terms"] = "f" * 64
    elif field == "plan":
        record[field]["seed"] = 1
    elif field == "minimum_window_seconds":
        record[field] = 3.0
    elif field == "hardware":
        record[field]["cpu_model"] = "foreign"
    elif field == "source":
        record["environment"][field]["commit"] = "f" * 40
    else:
        record[field] = 2 if field == "threads" else "f" * 64
    paths[1].write_text(json.dumps(record), encoding="utf-8")
    output = tmp_path / "costs.parquet"
    assert (
        extraction_costs_table.run(
            costs=paths, cost_model=REPOSITORY / "config/cost_model.json", output=output
        )
        is ExitCode.REFUSED
    )
    assert field in caplog.text
    assert str(paths[1]) in caplog.text
    assert not output.exists()


@pytest.mark.usefixtures("measurement_adapters")
def test_measurement_samples_seeded_notes_in_file_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Seed 0 vybere indexy 3 a 1; dávka zachová pořadí souboru 1 a 3."""
    paths = _paths(tmp_path)
    protocol = json.loads(paths.protocol.read_bytes())
    protocol["latency"].update(samples=2, seed=0)
    protocol_path = tmp_path / "protocol.json"
    protocol_path.write_text(json.dumps(protocol), encoding="utf-8")
    process = Mock(return_value=[])
    monkeypatch.setattr(ExtractionPath, "slots", process)

    assert _run(replace(paths, protocol=protocol_path)) is ExitCode.OK

    batches = [
        call.args[0] for call in process.call_args_list if len(call.args[0]) == 2
    ]
    assert [[note_id for note_id, _ in batch] for batch in batches] == [
        ["synthetic-note-b", "synthetic-note-d"],
        ["synthetic-note-b", "synthetic-note-d"],
    ]


@pytest.mark.parametrize(
    "extras",
    [("ner_config",), ("mentions_manifest",), ("ner_config", "mentions_manifest")],
)
def test_rules_refuse_model_inputs(
    tmp_path: Path,
    measurement_adapters: Mock,
    caplog: pytest.LogCaptureFixture,
    extras: tuple[str, ...],
) -> None:
    """Pravidla nesmějí přijmout konfiguraci ani neověřený manifest modelu."""
    paths = _paths(tmp_path, "stanza-i2b2")
    _model_lineage(paths, "stanza-i2b2")
    slots = json.loads(paths.slots_manifest.read_bytes()) | {"mentions_sha256": None}
    paths.slots_manifest.write_text(json.dumps(slots), encoding="utf-8")
    assert paths.mentions_manifest is not None
    mentions = json.loads(paths.mentions_manifest.read_bytes()) | {
        "cohort_sha256": "f" * 64
    }
    paths.mentions_manifest.write_text(json.dumps(mentions), encoding="utf-8")
    paths = replace(
        paths,
        **{
            name: None
            for name in ("ner_config", "mentions_manifest")
            if name not in extras
        },
    )

    assert _run(paths) is ExitCode.REFUSED
    assert all(name in caplog.text for name in extras)
    assert not paths.costs.exists()
    measurement_adapters.assert_not_called()


def test_measurement_refuses_incomplete_cohort(
    tmp_path: Path,
    measurement_adapters: Mock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Manifest slibuje 5 zpráv, kohorta má 4; cesta se nesmí načíst."""
    paths = _paths(tmp_path, "stanza-i2b2")
    _model_lineage(paths, "stanza-i2b2")
    manifest = json.loads(paths.slots_manifest.read_bytes()) | {"notes": 5}
    paths.slots_manifest.write_text(json.dumps(manifest), encoding="utf-8")

    assert _run(paths, method="stanza-i2b2") is ExitCode.REFUSED
    assert (
        "Počet zpráv kohorty neodpovídá vzorku manifestu extrakce." in caplog.messages
    )
    assert not paths.costs.exists()
    measurement_adapters.assert_not_called()
