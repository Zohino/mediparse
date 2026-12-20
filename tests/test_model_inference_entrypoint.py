"""Vstupní bod kroku infer_model: uložený model nad odloženými zprávami."""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
from contextlib import contextmanager
from dataclasses import replace
from threading import Event
from types import SimpleNamespace
from typing import TYPE_CHECKING, Final, NamedTuple
from unittest.mock import Mock

import pynvml
import pytest

from mediparse.domain.costs import GpuMeasurement, GpuUsage, InferenceCosts, LatencyPlan
from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.environment import GpuDevice
from mediparse.domain.matrix import Ablation
from mediparse.domain.model_input import TextPreprocessing
from mediparse.domain.run_manifest import InferenceManifest, RunManifest
from mediparse.entrypoints import model_inference, model_training
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.infrastructure import nvml_gpu
from mediparse.infrastructure.branch_model import TfidfModel
from mediparse.infrastructure.branch_model_file import BranchModelDirectory
from mediparse.infrastructure.file_digest import file_sha256
from mediparse.infrastructure.machine_hardware import machine_hardware
from mediparse.infrastructure.note_table import ParquetNoteTable
from mediparse.infrastructure.prediction_table import ParquetPredictionTable
from mediparse.infrastructure.section_lexicon_config import load_section_lexicon
from tests.model_support import (
    ACRONYM_VOCABULARY,
    SEPARABLE_VOCABULARY,
    SPELLING_VOCABULARY,
    sectioned_notes,
    separable_notes,
    with_negative_controls,
)
from tests.support import (
    REPOSITORY_DECISION_RULE,
    REPOSITORY_DIAGNOSIS_CANDIDATES,
    REPOSITORY_SECTION_HEADERS,
    fixed_revision,
    logged,
)
from tests.training_support import training_inputs

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from pathlib import Path

    from mediparse.domain.representation import Device


PATIENTS: Final = 48


class Trained(NamedTuple):
    """Cesty k výstupům tréninku."""

    notes: Path
    lemmas: Path
    manifest: Path
    model: Path
    predictions: Path


# Volby syntetického korpusu a předzpracování jsou nezávislé osy testu.
def _train(  # ruff: ignore[too-many-arguments]
    root: Path,
    *,
    strip: bool = False,
    lemmatized: bool = False,
    sections: bool = False,
    normalize: bool = False,
    vocabulary: tuple[str, str] | None = None,
) -> Trained:
    corpus = (
        sectioned_notes(PATIENTS)
        if sections
        else separable_notes(
            PATIENTS,
            vocabulary or (SPELLING_VOCABULARY if normalize else SEPARABLE_VOCABULARY),
        )
    )
    if sections or normalize:
        corpus = with_negative_controls(corpus)
    ablation = Ablation.STRIP if strip else None
    if lemmatized:
        ablation = Ablation.LEMMATIZED
    paths = training_inputs(
        root,
        corpus,
        tuned=TextPreprocessing.NORMALIZED if normalize else TextPreprocessing.NONE,
        ablation=ablation,
    )
    corpus = ParquetNoteTable(paths.corpus.cohort).read()
    ParquetNoteTable(paths.corpus.lemmas).write(
        replace(
            note,
            text="positivelemma"
            if note.has_label(Diagnosis.DIABETES)
            else "negativelemma",
        )
        for note in corpus
    )
    candidates = root / "candidates.json"
    shutil.copy(REPOSITORY_DIAGNOSIS_CANDIDATES, candidates)
    paths = replace(paths, corpus=replace(paths.corpus, candidates=candidates))
    trained = Trained(
        paths.corpus.cohort,
        paths.corpus.lemmas,
        paths.manifest,
        paths.model,
        paths.predictions,
    )
    code = model_training.run(
        paths=paths,
        row_id="row",
        fold=0,
        environ={},
        revision=fixed_revision,
        cuda_visible_devices="",
        cuda_device_order=None,
    )
    assert code is ExitCode.OK
    return trained


def _infer(
    trained: Trained,
    tmp_path: Path,
    *,
    cuda_visible_devices: str | None = "",
    threads: int = 2,
    device: Device = "cpu",
    **changes: Path,
) -> ExitCode:
    inference = changes.get("inference", tmp_path / "inference.parquet")
    paths = model_inference.InferencePaths(
        lemmas=trained.lemmas,
        cohort=trained.notes,
        training_manifest=trained.manifest,
        rule=REPOSITORY_DECISION_RULE,
        manifest=inference.with_suffix(".manifest.json"),
        lexicon=REPOSITORY_SECTION_HEADERS,
        model=trained.model,
        predictions=trained.predictions,
        inference=inference,
        costs=inference.with_suffix(".costs.json"),
    )
    return model_inference.run(
        environ={},
        threads=threads,
        device=device,
        paths=replace(paths, **changes),
        revision=fixed_revision,
        cuda_visible_devices=cuda_visible_devices,
        cuda_device_order=None,
    )


def test_writes_verified_held_out_predictions(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Uložený model reprodukuje predikce i z pracovního adresáře mimo git."""
    caplog.set_level(logging.INFO, logger="mediparse.application.model_inference_run")
    trained = _train(tmp_path)
    inference = tmp_path / "build" / "inference.parquet"
    monkeypatch.chdir(tmp_path)

    code = _infer(trained, tmp_path, inference=inference)

    assert code is ExitCode.OK

    rows = ParquetPredictionTable(inference).read()
    expected = ParquetPredictionTable(trained.predictions).read()
    assert logged(
        caplog, "mediparse.application.model_inference_run", level=logging.INFO
    ) == [
        f"Uložený model {trained.model} odpovídá tréninku, ověřených predikcí: {len(expected)}, přehozených labelů u prahu: 0, největší rozdíl skóre: 0.0e+00."
    ]
    assert [
        (row.row_id, row.fold, row.note_id, row.subject_id, row.diagnosis)
        for row in rows
    ] == [
        (row.row_id, row.fold, row.note_id, row.subject_id, row.diagnosis)
        for row in expected
    ]
    assert [row.predicted for row in rows] == [row.predicted for row in expected]
    assert [row.score for row in rows] == pytest.approx(
        [row.score for row in expected], rel=1e-9, abs=1e-9
    )


def test_missing_model_is_refused(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Chybějící model krok odmítne s hláškou a bez tracebacku."""
    trained = _train(tmp_path)
    inference = tmp_path / "inference.parquet"

    code = _infer(trained, tmp_path, model=tmp_path / "none.skops")

    assert code is ExitCode.REFUSED
    assert not inference.exists()
    assert not inference.with_suffix(".costs.json").exists()
    assert "none.skops" in caplog.text
    assert "Traceback" not in caplog.text


def test_missing_predictions_are_refused(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Chybějící predikce krok odmítnou s hláškou a bez tracebacku."""
    trained = _train(tmp_path)
    inference = tmp_path / "inference.parquet"

    code = _infer(trained, tmp_path, predictions=tmp_path / "none.parquet")

    assert code is ExitCode.REFUSED
    assert not inference.exists()
    assert not inference.with_suffix(".costs.json").exists()
    assert "none.parquet" in caplog.text
    assert "Traceback" not in caplog.text


def test_tampered_predictions_are_refused(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Predikce, které uložený model nereprodukuje, krok odmítne jako nesoulad."""
    trained = _train(tmp_path)
    table = ParquetPredictionTable(trained.predictions)
    first, *rest = table.read()
    table.write([replace(first, predicted=not first.predicted), *rest])
    manifest = json.loads(trained.manifest.read_bytes())
    manifest["predictions_sha256"] = file_sha256(trained.predictions)
    trained.manifest.write_text(json.dumps(manifest), encoding="utf-8")
    inference = tmp_path / "inference.parquet"

    code = _infer(trained, tmp_path)

    assert code is ExitCode.REFUSED
    assert not inference.exists()
    assert not inference.with_suffix(".costs.json").exists()
    assert all(item.note_id not in caplog.text for item in (first, *rest))
    assert "Nesoulad" in caplog.text


def test_stripped_training_and_inference_agree(tmp_path: Path) -> None:
    """Trénink se stripem a inference se stejným configem projdou a zapíšou predikce."""
    trained = _train(tmp_path, strip=True, sections=True)
    inference = tmp_path / "inference.parquet"

    code = _infer(trained, tmp_path)

    assert code is ExitCode.OK
    assert inference.exists()


def test_model_trained_without_strip_mismatches_stripped_inference(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Inference čte přepínač: naučené slovo leží jen v odstraněné sekci, skóre se změní."""
    trained = _train(tmp_path, strip=False, sections=True)
    stripping = tmp_path / "strip.json"
    manifest = json.loads(trained.manifest.read_bytes())
    manifest["input"]["strip_diagnostic_sections"] = True
    manifest["diagnostic_strip"] = {
        "sections": list(
            load_section_lexicon(REPOSITORY_SECTION_HEADERS).diagnostic_sections
        ),
        "lexicon_sha256": file_sha256(REPOSITORY_SECTION_HEADERS),
    }
    stripping.write_text(json.dumps(manifest), encoding="utf-8")
    inference = tmp_path / "inference.parquet"

    code = _infer(trained, tmp_path, training_manifest=stripping)

    assert code is ExitCode.REFUSED
    assert not inference.exists()
    assert not inference.with_suffix(".costs.json").exists()
    assert "Nesoulad" in caplog.text


def test_normalized_model_infers_from_raw_notes(tmp_path: Path) -> None:
    """Model s normalizací klasifikuje syrové zprávy."""
    trained = _train(tmp_path, normalize=True)
    inference = tmp_path / "inference.parquet"

    code = _infer(trained, tmp_path)

    assert code is ExitCode.OK
    assert inference.exists()


def test_model_with_acronyms_infers_without_candidates_file(tmp_path: Path) -> None:
    """Slovník zkratek nese model: po smazání souboru kandidátů inference predikce reprodukuje."""
    trained = _train(tmp_path, normalize=True, vocabulary=ACRONYM_VOCABULARY)
    (tmp_path / "candidates.json").unlink()
    inference = tmp_path / "inference.parquet"

    code = _infer(trained, tmp_path)

    assert code is ExitCode.OK
    assert inference.exists()


def test_writes_aggregate_costs_with_measurement_plan(tmp_path: Path) -> None:
    """Soubor nákladů se načte zpět s plánem 10/1000 a skutečným počtem vzorků."""
    trained = _train(tmp_path)
    costs = tmp_path / "costs" / "inference.json"

    code = _infer(trained, tmp_path, costs=costs)

    written = InferenceCosts.model_validate_json(costs.read_text(encoding="utf-8"))
    count = len({
        row.note_id for row in ParquetPredictionTable(trained.predictions).read()
    })
    assert code is ExitCode.OK
    assert written.size.file_bytes == sum(
        item.stat().st_size for item in trained.model.rglob("*") if item.is_file()
    )
    loaded = BranchModelDirectory(trained.model).load()
    assert isinstance(loaded.model, TfidfModel)
    assert written.size.parameters == 11 * len(loaded.model.vectorizer.vocabulary_) + 5
    assert written.plan == LatencyPlan(warmup=10, samples=1000, seed=0)
    assert written.latency.samples == min(1000, count)
    assert written.batch.notes == count
    assert written.hardware == machine_hardware(gpus=())
    assert written.hardware.gpus == ()
    assert written.gpu.devices == ()


@pytest.mark.parametrize(("threads", "expected"), [(22, 6), (4, 4)])
def test_inference_records_visible_gpu_and_measurement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, threads: int, expected: int
) -> None:
    """Soubor nákladů inference propojí HW s měřením stejného zařízení."""
    trained = _train(tmp_path)
    device = GpuDevice(name="Fake GPU", memory_total_bytes=1000)
    measurement = GpuMeasurement(
        seconds=2.0,
        devices=(
            GpuUsage(
                device=device,
                energy_joules=3.5,
                memory_used_start_bytes=100,
                memory_used_peak_bytes=300,
            ),
        ),
    )
    limits: list[int] = []

    @contextmanager
    def recording_limit(threads: int) -> Generator[None]:
        limits.append(threads)
        yield

    monkeypatch.setattr(
        model_inference,
        "ProcessThreads",
        lambda: SimpleNamespace(limit=recording_limit),
    )
    cold = GpuMeasurement(
        seconds=1.0,
        devices=(
            GpuUsage(
                device=device,
                energy_joules=1.5,
                memory_used_start_bytes=50,
                memory_used_peak_bytes=250,
            ),
        ),
    )
    windows = iter((cold, measurement))

    @contextmanager
    def monitor(visible: str | None, order: str | None) -> Generator[SimpleNamespace]:
        assert visible is not None
        assert not visible
        assert order is None
        window = next(windows)
        closed = Event()

        def result() -> GpuMeasurement:
            assert closed.is_set(), "Náklady se smí číst až po uzavření okna."
            return window

        try:
            yield SimpleNamespace(devices=(device,), measurement=result)
        finally:
            closed.set()
        assert (tmp_path / "inference.parquet").exists() == (window is measurement)

    monkeypatch.setattr(nvml_gpu, "gpu_monitor", monitor)
    code = _infer(trained, tmp_path, threads=threads)

    assert code is ExitCode.OK
    costs = InferenceCosts.model_validate_json(
        (tmp_path / "inference.costs.json").read_text(encoding="utf-8")
    )
    assert costs.hardware.gpus == (device,)
    assert costs.gpu == measurement
    assert costs.cold_start.gpu == cold
    assert limits == [expected, expected]
    assert costs.threads == expected
    assert costs.device == "cpu"


def test_nvml_error_refuses_inference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Chyba NVML při studeném startu odmítne inferenci bez predikcí i nákladů."""
    trained = _train(tmp_path)
    monkeypatch.setattr(
        pynvml,
        "nvmlInit",
        Mock(side_effect=pynvml.NVMLError(pynvml.NVML_ERROR_NO_PERMISSION)),
    )

    code = _infer(trained, tmp_path, cuda_visible_devices=None)

    assert code is ExitCode.REFUSED
    assert not (tmp_path / "inference.parquet").exists()
    assert not (tmp_path / "inference.costs.json").exists()


def test_inference_main_forwards_cuda_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Composition root předá do run prostředí CUDA i zdroj revize."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-synthetic")
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    revision = Mock(return_value=fixed_revision)
    monkeypatch.setattr(model_inference, "revision_source", revision)
    execute = Mock(return_value=ExitCode.OK)
    monkeypatch.setattr(model_inference, "run", execute)
    monkeypatch.setattr(model_inference, "configure_logging", Mock())
    code = model_inference.main(
        paths=model_inference.InferencePaths(
            lemmas=tmp_path / "lemmas-en.parquet",
            cohort=tmp_path / "notes.parquet",
            training_manifest=tmp_path / "manifest.json",
            rule=REPOSITORY_DECISION_RULE,
            manifest=tmp_path / "inference_manifest.json",
            lexicon=tmp_path / "lexicon.json",
            model=tmp_path / "model",
            predictions=tmp_path / "predictions.parquet",
            inference=tmp_path / "inference.parquet",
            costs=tmp_path / "costs.json",
        ),
        threads=2,
        device="cpu",
        log=tmp_path / "infer.log",
    )
    assert code is ExitCode.OK
    assert execute.call_args.kwargs["cuda_visible_devices"] == "GPU-synthetic"
    assert execute.call_args.kwargs["cuda_device_order"] == "PCI_BUS_ID"
    revision.assert_called_once_with(
        model_inference.os.environ, model_inference.Path.cwd()
    )
    assert execute.call_args.kwargs["revision"] is fixed_revision


def test_lemmatized_inference_matches_training(tmp_path: Path) -> None:
    """Inference reprodukuje lemmatizovaný trénink a odmítne záměnu za povrchový text."""
    trained = _train(tmp_path / "training", lemmatized=True)
    assert _infer(trained, tmp_path / "inference") is ExitCode.OK
    shutil.copyfile(trained.notes, trained.lemmas)
    assert _infer(trained, tmp_path / "inference") is ExitCode.REFUSED


type TamperedInput = tuple[Path, Path, str | None]


def _tamper_predictions(trained: Trained, training: RunManifest) -> TamperedInput:
    table = ParquetPredictionTable(trained.predictions)
    first, *rest = table.read()
    table.write([replace(first, score=first.score + 1.0), *rest])
    return trained.predictions, REPOSITORY_SECTION_HEADERS, training.predictions_sha256


def _change_note_text(path: Path) -> None:
    table = ParquetNoteTable(path)
    first, *rest = table.read()
    table.write([replace(first, text=first.text + " changed"), *rest])


def _tamper_cohort(trained: Trained, training: RunManifest) -> TamperedInput:
    _change_note_text(trained.notes)
    return trained.notes, REPOSITORY_SECTION_HEADERS, training.dataset_sha256


def _tamper_lemmas(trained: Trained, training: RunManifest) -> TamperedInput:
    _change_note_text(trained.lemmas)
    return trained.lemmas, REPOSITORY_SECTION_HEADERS, training.lemmas_sha256


def _tamper_lexicon(trained: Trained, training: RunManifest) -> TamperedInput:
    path = trained.manifest.with_name("foreign-lexicon.json")
    path.write_bytes(REPOSITORY_SECTION_HEADERS.read_bytes() + b"\n")
    assert training.diagnostic_strip is not None
    return path, path, training.diagnostic_strip.lexicon_sha256


@pytest.mark.parametrize(
    ("field", "tamper"),
    [
        ("predictions_sha256", _tamper_predictions),
        ("dataset_sha256", _tamper_cohort),
        ("lemmas_sha256", _tamper_lemmas),
        ("diagnostic_strip", _tamper_lexicon),
    ],
)
def test_foreign_input_is_refused_before_loading_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    field: str,
    tamper: Callable[[Trained, RunManifest], TamperedInput],
) -> None:
    """Změněný vstup se odmítne podle původu ještě před načtením modelu."""
    trained = _train(
        tmp_path, lemmatized=field == "lemmas_sha256", strip=field == "diagnostic_strip"
    )
    training = RunManifest.model_validate_json(trained.manifest.read_bytes())
    changed_path, lexicon, expected = tamper(trained, training)
    assert hashlib.sha256(changed_path.read_bytes()).hexdigest() != expected
    load = Mock(side_effect=AssertionError("Cizí vstup nesmí načíst model."))
    monkeypatch.setattr(model_inference.BranchModelDirectory, "load", load)
    assert _infer(trained, tmp_path, lexicon=lexicon) is ExitCode.REFUSED
    load.assert_not_called()
    assert f"Vstupy inference neodpovídají tréninku: {field}." in caplog.text
    assert not (tmp_path / "inference.parquet").exists()
    assert not (tmp_path / "inference.costs.json").exists()
    assert not (tmp_path / "inference.manifest.json").exists()


def test_inference_costs_carry_training_manifest_digest(tmp_path: Path) -> None:
    """Náklady ukazují na bajty vstupního manifestu tréninku."""
    trained = _train(tmp_path)
    assert _infer(trained, tmp_path) is ExitCode.OK
    costs = InferenceCosts.model_validate_json(
        (tmp_path / "inference.costs.json").read_bytes()
    )
    assert (
        costs.training_manifest_sha256
        == hashlib.sha256(trained.manifest.read_bytes()).hexdigest()
    )


@pytest.mark.parametrize(
    ("lemmatized", "strip"), [(False, False), (True, False), (False, True)]
)
def test_inference_writes_manifest_bound_to_training(
    tmp_path: Path, *, lemmatized: bool, strip: bool
) -> None:
    """Manifest obsahuje nezávisle vypočtené otisky a při opakování stejné bajty."""
    trained = _train(tmp_path, lemmatized=lemmatized, strip=strip)
    assert _infer(trained, tmp_path) is ExitCode.OK
    path = tmp_path / "inference.manifest.json"
    before = path.read_bytes()
    manifest = InferenceManifest.model_validate_json(before)
    assert manifest.borderline_labels == 0
    assert manifest.max_score_difference <= 1e-9
    assert (
        manifest.training_manifest_sha256
        == hashlib.sha256(trained.manifest.read_bytes()).hexdigest()
    )
    assert (
        manifest.predictions_sha256
        == hashlib.sha256(trained.predictions.read_bytes()).hexdigest()
    )
    assert (
        manifest.inference_sha256
        == hashlib.sha256((tmp_path / "inference.parquet").read_bytes()).hexdigest()
    )
    assert (
        manifest.dataset_sha256
        == hashlib.sha256(trained.notes.read_bytes()).hexdigest()
    )
    assert (
        manifest.decision_rule_sha256
        == hashlib.sha256(REPOSITORY_DECISION_RULE.read_bytes()).hexdigest()
    )
    listing = "".join(
        f"{hashlib.sha256(item.read_bytes()).hexdigest()}  {item.relative_to(trained.model).as_posix()}\n"
        for item in sorted(trained.model.rglob("*"))
        if item.is_file()
    )
    assert manifest.model_files_sha256 == hashlib.sha256(listing.encode()).hexdigest()
    assert (
        manifest.environment.packages.keys()
        == json.loads(trained.manifest.read_bytes())["environment"]["packages"].keys()
    )
    assert manifest.lemmas_sha256 == (
        hashlib.sha256(trained.lemmas.read_bytes()).hexdigest() if lemmatized else None
    )
    assert manifest.diagnostic_strip == (
        RunManifest.model_validate_json(trained.manifest.read_bytes()).diagnostic_strip
        if strip
        else None
    )
    assert _infer(trained, tmp_path) is ExitCode.OK
    assert path.read_bytes() == before


def test_missing_training_package_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Chybějící balíček se odmítne před modelem a bez výstupů."""
    trained = _train(tmp_path)
    training = json.loads(trained.manifest.read_bytes())
    training["environment"]["packages"]["mediparse-neexistuje"] = "1.0"
    trained.manifest.write_text(json.dumps(training), encoding="utf-8")
    load = Mock(side_effect=AssertionError("Chybí knihovna modelu."))
    monkeypatch.setattr(model_inference.BranchModelDirectory, "load", load)
    assert _infer(trained, tmp_path) is ExitCode.REFUSED
    load.assert_not_called()
    assert "mediparse-neexistuje" in caplog.text
    assert not (tmp_path / "inference.parquet").exists()
    assert not (tmp_path / "inference.costs.json").exists()
    assert not (tmp_path / "inference.manifest.json").exists()


def test_non_reference_machine_logs_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Stroj bez viditelné GPU doběhne s jedním varováním use casu."""
    trained = _train(tmp_path)
    assert _infer(trained, tmp_path) is ExitCode.OK
    warnings = logged(
        caplog, "mediparse.application.model_inference_run", level=logging.WARNING
    )
    assert len(warnings) == 1
    assert "referenčním stroji" in warnings[0]


def test_manifest_records_nonzero_prediction_agreement(tmp_path: Path) -> None:
    """Posun očekávaného skóre o 5e-10 přes práh se přenese do manifestu."""
    trained = _train(tmp_path)
    training = RunManifest.model_validate_json(trained.manifest.read_bytes())
    table = ParquetPredictionTable(trained.predictions)
    predictions = list(table.read())
    position, item = next(
        (position, item)
        for position, item in enumerate(predictions)
        if item.diagnosis is Diagnosis.DIABETES
        and item.predicted
        and item.score == training.thresholds[Diagnosis.DIABETES]
    )
    predictions[position] = replace(item, score=item.score - 5e-10, predicted=False)
    table.write(predictions)
    manifest = json.loads(trained.manifest.read_bytes())
    manifest["predictions_sha256"] = file_sha256(trained.predictions)
    trained.manifest.write_text(json.dumps(manifest), encoding="utf-8")

    assert _infer(trained, tmp_path) is ExitCode.OK

    agreement = InferenceManifest.model_validate_json(
        (tmp_path / "inference.manifest.json").read_bytes()
    )
    assert agreement.borderline_labels == 1
    assert agreement.max_score_difference == pytest.approx(5e-10, rel=1e-3, abs=0)


def test_cuda_unavailable_refuses_inference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nedostupná CUDA odmítne měření před vytvořením výstupů."""
    torch = pytest.importorskip("torch")
    trained = _train(tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    assert _infer(trained, tmp_path, device="cuda") is ExitCode.REFUSED
    assert not (tmp_path / "inference.parquet").exists()
    assert not (tmp_path / "inference.costs.json").exists()


def test_cuda_device_is_passed_to_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Composition root předá požadované zařízení zdroji modelu i nákladům."""
    trained = _train(tmp_path)
    require = Mock()
    monkeypatch.setattr(model_inference, "require_device", require)
    source = Mock(side_effect=lambda path, **_kwargs: BranchModelDirectory(path, "cpu"))
    monkeypatch.setattr(model_inference, "BranchModelDirectory", source)

    assert _infer(trained, tmp_path, device="cuda") is ExitCode.OK
    require.assert_called_once_with("cuda")
    source.assert_called_once_with(trained.model, device="cuda")
    costs = InferenceCosts.model_validate_json(
        (tmp_path / "inference.costs.json").read_text(encoding="utf-8")
    )
    assert costs.device == "cuda"
