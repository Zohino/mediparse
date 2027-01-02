"""Vstupní bod kroku train_model: model a predikce, odmítnutí a determinismus."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from typing import TYPE_CHECKING, Final, Literal
from unittest.mock import Mock

import pynvml
import pytest

from mediparse.domain.costs import (
    GpuMeasurement,
    GpuUsage,
    InferenceCosts,
    TrainingCosts,
)
from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.environment import GpuDevice
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.language import Language
from mediparse.domain.matrix import Ablation
from mediparse.domain.model_input import TextForm, TextPreprocessing
from mediparse.domain.run_manifest import RunManifest
from mediparse.domain.split import held_out_patients
from mediparse.entrypoints import model_inference, model_training
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.entrypoints.model_corpus_paths import ModelCorpusPaths
from mediparse.entrypoints.model_inference import InferencePaths
from mediparse.entrypoints.model_training import TrainingPaths
from mediparse.infrastructure import (
    branch_model,
    nvml_gpu,
    package_versions,
    sklearn_families,
)
from mediparse.infrastructure.branch_model_file import BranchModelDirectory
from mediparse.infrastructure.diagnosis_candidates_file import load_text_normalization
from mediparse.infrastructure.file_digest import file_sha256
from mediparse.infrastructure.machine_hardware import machine_hardware
from mediparse.infrastructure.note_table import ParquetNoteTable
from mediparse.infrastructure.prediction_table import ParquetPredictionTable
from mediparse.infrastructure.sklearn_split import StratifiedGroupFolds
from mediparse.infrastructure.split_table import ParquetSplitTable
from mediparse.infrastructure.stage_config import load_stage_config
from mediparse.infrastructure.windows_energy import WindowsPackageEnergy
from mediparse.synthetic.domain.synthetic_mimic import input_notes
from tests.corpus_support import write_lemma_manifest
from tests.model_support import (
    ACRONYM_VOCABULARY,
    BEST_PARAMS,
    CLASSICAL_WINNER_PARAMS,
    OVERLAPPING,
    SPELLING_VOCABULARY,
    VARIANT_VOCABULARY,
    sectioned_notes,
    separable_notes,
    with_negative_controls,
    write_raw_split,
    write_split,
)
from tests.stage_support import network_stage_config, word2vec_stage_config
from tests.support import (
    REPOSITORY,
    REPOSITORY_DIAGNOSIS_CANDIDATES,
    REPOSITORY_MEASUREMENT_PROTOCOL,
    REPOSITORY_SECTION_HEADERS,
    REVISION,
    fixed_revision,
    logged,
    missing_revision,
)
from tests.synthetic_support import repository_source
from tests.training_support import training_inputs

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

    from mediparse.domain.environment import Hardware, SourceRevision
    from mediparse.domain.stage_tuning import StageTuningConfig

PATIENTS: Final = 48


def _write_stage(root: Path, stage: StageTuningConfig) -> Path:
    path = root / "custom_stage.json"
    path.write_text(stage.model_dump_json(), encoding="utf-8")
    return path


def _corpus(paths: TrainingPaths, **changes: Path) -> TrainingPaths:
    return replace(paths, corpus=replace(paths.corpus, **changes))


def _under(paths: TrainingPaths, directory: Path) -> TrainingPaths:
    return replace(
        paths,
        model=directory / "model",
        predictions=directory / "predictions.parquet",
        manifest=directory / "run_manifest.json",
        costs=directory / "training_costs.json",
    )


def _existing(paths: TrainingPaths) -> list[Path]:
    return [
        path
        for path in (paths.model, paths.predictions, paths.manifest, paths.costs)
        if path.exists()
    ]


def _run(
    paths: TrainingPaths,
    row_id: str = "row",
    revision: Callable[[], SourceRevision] = fixed_revision,
) -> ExitCode:
    return model_training.run(
        paths=paths,
        row_id=row_id,
        fold=0,
        environ={},
        revision=revision,
        cuda_visible_devices="",
        cuda_device_order=None,
    )


def _expected_training_log(paths: TrainingPaths, best_epoch: int | None) -> str:
    shared = ParquetSplitTable(paths.corpus.split).read()
    holdout = shared.split.holdout(ParquetNoteTable(paths.corpus.cohort).read(), 0)
    held = held_out_patients(holdout.train, 3, 0, StratifiedGroupFolds.partition)
    validation = sum(note.subject_id in held for note in holdout.train)
    return f"Model: {len(holdout.train) - validation} fit, {validation} validačních a {len(holdout.test)} testovacích zpráv, best_epoch {best_epoch}, uložen do {paths.model}."


def test_writes_model_and_predictions(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Běh uloží načitatelný model a predikce testovacích zpráv s row_id a foldem 0."""
    caplog.set_level(logging.INFO, logger="mediparse.application.model_training_run")
    paths = training_inputs(tmp_path)
    outputs = _under(paths, tmp_path / "build")

    code = _run(outputs)

    rows = ParquetPredictionTable(outputs.predictions).read()
    assert logged(caplog, "mediparse.application.model_training_run") == [
        _expected_training_log(outputs, None)
    ]
    assert code is ExitCode.OK
    assert rows
    assert {(row.row_id, row.fold) for row in rows} == {("row", 0)}
    assert (
        BranchModelDirectory(outputs.model)
        .load()
        .classify([OVERLAPPING[0] + " visit 0"])[0][Diagnosis.DIABETES]
        .predicted
    )
    written = RunManifest.model_validate_json(
        outputs.manifest.read_text(encoding="utf-8")
    )
    assert (
        len({
            paths.corpus.cohort.read_bytes(),
            outputs.predictions.read_bytes(),
            paths.settings.read_bytes(),
        })
        == 3
    )
    assert (
        written.dataset_sha256
        == hashlib.sha256(paths.corpus.cohort.read_bytes()).hexdigest()
    )
    assert (
        written.predictions_sha256
        == hashlib.sha256(outputs.predictions.read_bytes()).hexdigest()
    )
    assert (
        written.config_sha256 == hashlib.sha256(paths.settings.read_bytes()).hexdigest()
    )
    assert (
        written.parameters
        == json.loads(paths.refinement.read_text(encoding="utf-8"))["best_params"]
    )
    assert written.thresholds == BranchModelDirectory(outputs.model).load().thresholds
    assert all(
        row.predicted == (row.score >= written.thresholds[row.diagnosis])
        for row in rows
    )
    assert written.stage_config_sha256 == file_sha256(paths.stage)
    assert len(rows) == 5 * len({row.note_id for row in rows})
    assert written.validation_parts == 3
    assert written.converged is True
    assert written.seed == 0
    assert written.split_seed == 0
    assert written.split_folds == 2
    assert (
        written.split_sha256
        == ParquetSplitTable(paths.corpus.split).read().split.sha256()
    )
    assert written.row_id == "row"
    assert written.environment.source == REVISION
    assert written.hardware == machine_hardware(gpus=())
    costs = TrainingCosts.model_validate_json(outputs.costs.read_text(encoding="utf-8"))
    assert costs.gpu.devices == ()
    assert written.hardware.gpus == ()
    assert written.model_revision is None
    assert written.tokenizer_revision is None
    assert written.model == "word/nb_svm"
    assert set(model_training.PACKAGES) <= written.environment.packages.keys()
    assert (
        not {"optuna", "lightgbm", "fasttext", "joblib"}
        & written.environment.packages.keys()
    )


@pytest.mark.parametrize(
    ("change", "missing"),
    [
        (lambda paths, path: _corpus(paths, cohort=path), "none.parquet"),
        (lambda paths, path: replace(paths, settings=path), "none.json"),
        (lambda paths, path: _corpus(paths, split=path), "none-splits.parquet"),
    ],
    ids=["table", "config", "split"],
)
def test_missing_input_is_refused(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    change: Callable[[TrainingPaths, Path], TrainingPaths],
    missing: str,
) -> None:
    """Chybějící tabulka, config tréninku nebo soubor splitu krok odmítne, nic nevznikne a log jmenuje soubor."""
    paths = change(training_inputs(tmp_path), tmp_path / missing)

    code = _run(paths)

    assert code is ExitCode.REFUSED
    assert _existing(paths) == []
    assert missing in caplog.text


def test_diagnosis_without_positives_is_refused(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Diagnóza bez pozitivních pacientů krok odmítne a nic nevznikne."""
    paths = training_inputs(tmp_path)
    table = ParquetNoteTable(paths.corpus.cohort)
    table.write(
        replace(n, labels=n.labels - {Diagnosis.PNEUMONIA}) for n in table.read()
    )

    code = _run(paths)

    assert code is ExitCode.REFUSED
    assert _existing(paths) == []
    assert "pneumonia" in caplog.text


def test_split_with_subject_in_two_folds_is_refused(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Pacient ve dvou foldech krok odmítne hláškou o úniku a bez jeho id v logu.

    Otisk sedí podle kontraktu ``Split.sha256``. Bez invariantu by adaptér soubor
    přijal a krok by skončil REFUSED jinou hláškou; rozhoduje aserce na hlášku úniku.
    """
    paths = training_inputs(tmp_path)
    rows = [(90000001, 0), (90000001, 1), (90000002, 1)]
    lines = "".join(f"{subject}\t{fold}\n" for subject, fold in rows)
    write_raw_split(
        paths.corpus.split,
        rows,
        {"folds": 2, "seed": 0, "sha256": hashlib.sha256(lines.encode()).hexdigest()},
    )

    code = _run(paths)

    assert code is ExitCode.REFUSED
    assert _existing(paths) == []
    assert "ve více částech splitu: 1" in caplog.text
    assert "90000001" not in caplog.text
    assert "90000002" not in caplog.text


def test_manifest_split_comes_from_split_file(tmp_path: Path) -> None:
    """Seed, počet foldů a otisk manifestu jsou ze souboru splitu, ne z configu."""
    corpus = separable_notes(PATIENTS, OVERLAPPING)
    paths = training_inputs(tmp_path)
    shared = write_split(paths.corpus.split, corpus, seed=5, folds=3)

    code = _run(paths)

    written = RunManifest.model_validate_json(
        paths.manifest.read_text(encoding="utf-8")
    )
    assert code is ExitCode.OK
    assert (written.split_seed, written.split_folds) == (5, 3)
    assert written.split_sha256 == shared.split.sha256()


def _successful_run(root: Path, seed: int, name: str) -> TrainingPaths:
    paths = training_inputs(root, seed=seed)
    outputs = _under(paths, root / name)
    assert _run(outputs) is ExitCode.OK
    return outputs


def _manifest_bytes(root: Path, seed: int, name: str) -> bytes:
    return _successful_run(root, seed, name).manifest.read_bytes()


def test_repeated_runs_preserve_manifest_and_prediction_scores(tmp_path: Path) -> None:
    """Dva běhy se stejnými vstupy zachovají manifest i všechny labely a skóre."""
    first = _successful_run(tmp_path, 0, "first")
    second = _successful_run(tmp_path, 0, "second")
    assert first.manifest.read_bytes() == second.manifest.read_bytes()
    assert (
        ParquetPredictionTable(first.predictions).read()
        == ParquetPredictionTable(second.predictions).read()
    )


def test_seed_changes_manifest(tmp_path: Path) -> None:
    """Jiný seed modelu dá jiný seed i hash configu, ale týž split."""
    first = RunManifest.model_validate_json(_manifest_bytes(tmp_path, 0, "a"))
    other = RunManifest.model_validate_json(_manifest_bytes(tmp_path, 1, "b"))

    assert (first.seed, other.seed) == (0, 1)
    assert first.config_sha256 != other.config_sha256
    assert first.split_sha256 == other.split_sha256


def test_unreadable_revision_is_refused_before_training(tmp_path: Path) -> None:
    """Revize, kterou nelze přečíst, krok odmítne a nevznikne nic."""
    paths = training_inputs(tmp_path)

    code = _run(paths, revision=missing_revision)

    assert code is ExitCode.REFUSED
    assert _existing(paths) == []


def test_unknown_hardware_is_refused_before_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Nezjistitelný HW odmítne běh před nákladným fit i před zápisem modelu."""
    paths = training_inputs(tmp_path)
    message = "Hardware stroje nelze zjistit ze systémových údajů."

    def unavailable_hardware(gpus: tuple[GpuDevice, ...]) -> Hardware:
        assert gpus == ()
        raise InvalidInputError(message)

    def unexpected_fit(*_args: object) -> None:
        pytest.fail("Trénink nesmí začít před úspěšným zjištěním HW.")

    monkeypatch.setattr(nvml_gpu, "machine_hardware", unavailable_hardware)
    monkeypatch.setattr(branch_model.SklearnBranchTrainer, "fit", unexpected_fit)

    code = _run(paths)

    assert code is ExitCode.REFUSED
    assert _existing(paths) == []
    assert message in caplog.text


def _manifest(outputs: TrainingPaths) -> RunManifest:
    return RunManifest.model_validate_json(outputs.manifest.read_text(encoding="utf-8"))


def test_manifest_records_strip_sections_and_lexicon_digest(tmp_path: Path) -> None:
    """Se stripem nese manifest klíče diagnostických sekcí a otisk lexikonu."""
    paths = training_inputs(
        tmp_path,
        ablation=Ablation.STRIP,
    )

    code = _run(paths)

    strip = _manifest(paths).diagnostic_strip
    assert code is ExitCode.OK
    assert strip is not None
    assert strip.sections == ("discharge_diagnosis",)
    assert strip.lexicon_sha256 == file_sha256(REPOSITORY_SECTION_HEADERS)


def test_manifest_without_strip_has_null_record(tmp_path: Path) -> None:
    """Bez stripu je ``diagnostic_strip`` v manifestu ``null``."""
    paths = training_inputs(tmp_path)

    code = _run(paths)

    assert code is ExitCode.OK
    assert (
        json.loads(paths.manifest.read_text(encoding="utf-8"))["diagnostic_strip"]
        is None
    )


def _lexicon(path: Path, *, extra_diagnostic: bool, synonym: str | None = None) -> Path:
    body = json.loads(REPOSITORY_SECTION_HEADERS.read_text(encoding="utf-8"))
    if extra_diagnostic:
        body["sections"]["past_medical_history"]["diagnostic"] = True
    if synonym:
        body["sections"]["allergies"]["synonyms"].append(synonym)
    path.write_text(json.dumps(body), encoding="utf-8")
    return path


def test_manifest_lists_diagnostic_sections_sorted(tmp_path: Path) -> None:
    """Sekce jsou seřazené, i když je lexikon deklaruje v opačném pořadí."""
    lexicon = _lexicon(tmp_path / "lexicon.json", extra_diagnostic=True)
    paths = training_inputs(
        tmp_path,
        ablation=Ablation.STRIP,
    )

    code = _run(_corpus(paths, lexicon=lexicon))

    strip = _manifest(paths).diagnostic_strip
    assert code is ExitCode.OK
    assert strip is not None
    assert strip.sections == ("discharge_diagnosis", "past_medical_history")


def test_synonym_change_changes_lexicon_digest(tmp_path: Path) -> None:
    """Změna synonyma při stejném datasetu a configu změní otisk lexikonu."""
    paths = training_inputs(
        tmp_path,
        ablation=Ablation.STRIP,
    )
    digests = []
    for name, synonym in (("a", None), ("b", "Allergy list")):
        lexicon = _lexicon(
            tmp_path / f"{name}.json", extra_diagnostic=False, synonym=synonym
        )
        outputs = _under(paths, tmp_path / name)
        assert _run(_corpus(outputs, lexicon=lexicon)) is ExitCode.OK
        strip = _manifest(outputs).diagnostic_strip
        assert strip is not None
        digests.append(strip.lexicon_sha256)

    assert digests[0] != digests[1]


def test_missing_lexicon_is_refused(tmp_path: Path) -> None:
    """Chybějící lexikon při zapnutém stripu krok odmítne a nic nevznikne."""
    paths = training_inputs(
        tmp_path,
        ablation=Ablation.STRIP,
    )

    code = _run(_corpus(paths, lexicon=tmp_path / "none.json"))

    assert code is ExitCode.REFUSED
    assert _existing(paths) == []


def test_strip_changes_scores_on_sectioned_notes(tmp_path: Path) -> None:
    """Trénink se stripem čte stripnutý text, takže skóre predikcí se liší od běhu bez stripu."""
    corpus = with_negative_controls(sectioned_notes(PATIENTS))
    scores = []
    for strip in (False, True):
        root = tmp_path / str(strip)
        root.mkdir()
        paths = training_inputs(
            root,
            corpus,
            ablation=Ablation.STRIP if strip else None,
        )
        assert _run(paths) is ExitCode.OK
        scores.append([
            row.score for row in ParquetPredictionTable(paths.predictions).read()
        ])

    assert scores[0] != scores[1]


def test_strip_removing_all_text_is_refused(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Strip, po kterém nezbyde žádný token, krok odmítne místo pádu vectorizeru."""
    corpus = [
        replace(note, text=f"Discharge Diagnosis:\n{note.text}\n")
        for note in separable_notes(PATIENTS, OVERLAPPING)
    ]
    paths = training_inputs(
        tmp_path,
        corpus,
        ablation=Ablation.STRIP,
    )

    code = _run(paths)

    assert code is ExitCode.REFUSED
    assert _existing(paths) == []
    assert "Traceback" not in caplog.text
    assert "žádný token" in caplog.text
    assert "diabetes insulin" not in caplog.text


def test_manifest_records_normalization_with_acronyms(tmp_path: Path) -> None:
    """Manifest zapíše ``None`` bez normalizace a slovník zkratek z configu s ní."""
    recorded = []
    for normalize in (False, True):
        root = tmp_path / str(normalize)
        root.mkdir()
        paths = training_inputs(
            root,
            tuned=TextPreprocessing.NORMALIZED if normalize else TextPreprocessing.NONE,
        )
        assert _run(paths) is ExitCode.OK
        manifest = _manifest(paths)
        assert manifest.input.text_preprocessing is (
            TextPreprocessing.NORMALIZED if normalize else TextPreprocessing.NONE
        )
        recorded.append(manifest.text_normalization)

    assert recorded[0] is None
    assert recorded[1] == load_text_normalization(
        REPOSITORY_DIAGNOSIS_CANDIDATES, variants=False
    )


def test_normalization_without_candidates_file_is_refused(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Zapnutá normalizace bez souboru kandidátů krok odmítne a nic nezapíše."""
    paths = training_inputs(
        tmp_path,
        tuned=TextPreprocessing.NORMALIZED,
    )

    code = _run(_corpus(paths, candidates=tmp_path / "none.json"))

    assert code is ExitCode.REFUSED
    assert _existing(paths) == []
    assert "none.json" in caplog.text


def test_candidates_file_is_not_read_without_normalization(tmp_path: Path) -> None:
    """Při vypnuté normalizaci se soubor kandidátů nečte, neexistující cesta projde."""
    paths = training_inputs(
        tmp_path,
        tuned=TextPreprocessing.NONE,
    )

    code = _run(_corpus(paths, candidates=tmp_path / "none.json"))

    assert code is ExitCode.OK


def test_normalization_merges_abbreviation_and_full_name(tmp_path: Path) -> None:
    """Zapojení v composition rootu: zkratka a vypsaný název dají se slovníkem stejné skóre.

    Bez něj by test prošel i tehdy, kdyby entrypoint slovník trenérovi nepředal.
    """
    corpus = with_negative_controls(separable_notes(PATIENTS, ACRONYM_VOCABULARY))
    scores = {}
    for normalize in (False, True):
        root = tmp_path / str(normalize)
        root.mkdir()
        paths = training_inputs(
            root,
            corpus,
            tuned=TextPreprocessing.NORMALIZED if normalize else TextPreprocessing.NONE,
        )
        candidates = root / "candidates.json"
        shutil.copy(REPOSITORY_DIAGNOSIS_CANDIDATES, candidates)
        assert _run(_corpus(paths, candidates=candidates)) is ExitCode.OK
        classifier = BranchModelDirectory(paths.model).load()
        scores[normalize] = {
            item[Diagnosis.DIABETES].score
            for item in classifier.classify(list(ACRONYM_VOCABULARY))
        }

    assert len(scores[False]) > 1
    assert len(scores[True]) == 1


def test_normalization_changes_scores_on_spelling_variants(tmp_path: Path) -> None:
    """Zprávy se liší jen zápisem dávky a věku: bez normalizace je model rozliší, s ní ne.

    Výchozí slovník testů žádné rozdíly zápisu nemá a test by prošel naprázdno.
    """
    corpus = with_negative_controls(separable_notes(PATIENTS, SPELLING_VOCABULARY))
    scores = {}
    for normalize in (False, True):
        root = tmp_path / str(normalize)
        root.mkdir()
        paths = training_inputs(
            root,
            corpus,
            tuned=TextPreprocessing.NORMALIZED if normalize else TextPreprocessing.NONE,
        )
        assert _run(paths) is ExitCode.OK
        scores[normalize] = {
            item[Diagnosis.DIABETES].score
            for item in BranchModelDirectory(paths.model)
            .load()
            .classify(SPELLING_VOCABULARY)
        }

    assert len(scores[False]) > 1
    assert len(scores[True]) == 1


def test_variant_switch_controls_model_and_manifest(tmp_path: Path) -> None:
    """Přepínač sjednotí skóre varianty a názvu a manifest nese právě použitý slovník."""
    corpus = with_negative_controls(separable_notes(PATIENTS, VARIANT_VOCABULARY))
    scores = {}
    for enabled in (False, True):
        root = tmp_path / str(enabled)
        root.mkdir()
        paths = training_inputs(
            root,
            corpus,
            tuned=TextPreprocessing.DICTIONARY
            if enabled
            else TextPreprocessing.NORMALIZED,
        )
        assert _run(paths) is ExitCode.OK
        manifest = _manifest(paths)
        assert manifest.input.text_preprocessing is (
            TextPreprocessing.DICTIONARY if enabled else TextPreprocessing.NORMALIZED
        )
        normalization = manifest.text_normalization
        assert normalization is not None
        assert normalization.acronyms
        if enabled:
            assert normalization.variants["kindey"] == "kidney"
        else:
            assert normalization.variants == {}
        classifier = BranchModelDirectory(paths.model).load()
        scores[enabled] = {
            item[Diagnosis.DIABETES].score
            for item in classifier.classify(VARIANT_VOCABULARY)
        }
    assert len(scores[False]) > 1
    assert len(scores[True]) == 1


def test_training_records_visible_gpu_and_measurement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Manifest a samostatné náklady nesou stejnou podvrženou kartu i měření."""
    paths = training_inputs(tmp_path)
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
    closed = Event()

    def result() -> GpuMeasurement:
        assert closed.is_set(), "Náklady se smí číst až po uzavření okna."
        return measurement

    @contextmanager
    def monitor(visible: str | None, order: str | None) -> Generator[SimpleNamespace]:
        assert visible is not None
        assert not visible
        assert order is None
        try:
            yield SimpleNamespace(devices=(device,), measurement=result)
        finally:
            closed.set()
        assert paths.model.exists(), "Trénink musí běžet uvnitř okna."

    monkeypatch.setattr(nvml_gpu, "gpu_monitor", monitor)
    code = _run(paths)

    assert code is ExitCode.OK
    assert _manifest(paths).hardware.gpus == (device,)
    written = TrainingCosts.model_validate_json(paths.costs.read_text(encoding="utf-8"))
    assert written.gpu == measurement


def test_nvml_error_refuses_training_before_fit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Chyba NVML nesmí začít trénink ani zapsat model, manifest nebo náklady."""
    paths = training_inputs(tmp_path)
    monkeypatch.setattr(
        pynvml,
        "nvmlInit",
        Mock(side_effect=pynvml.NVMLError(pynvml.NVML_ERROR_NO_PERMISSION)),
    )
    fit = Mock(side_effect=AssertionError("Trénink po chybě NVML nesmí začít."))
    monkeypatch.setattr(branch_model.SklearnBranchTrainer, "fit", fit)

    code = model_training.run(
        paths=paths,
        row_id="row",
        fold=0,
        environ={},
        revision=fixed_revision,
        cuda_visible_devices=None,
        cuda_device_order=None,
    )

    assert code is ExitCode.REFUSED
    assert _existing(paths) == []
    fit.assert_not_called()


@pytest.mark.parametrize(("gpus", "expected"), [(1, "GPU-synthetic"), (0, "")])
def test_training_main_forwards_cuda_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gpus: int, expected: str
) -> None:
    """Composition root předá obě proměnné CUDA i cestu nákladů do run."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-synthetic")
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    execute = Mock(return_value=ExitCode.OK)
    monkeypatch.setattr(model_training, "run", execute)
    monkeypatch.setattr(model_training, "configure_logging", Mock())
    code = model_training.main(
        paths=TrainingPaths(
            stage=REPOSITORY / "config/stage_classical.json",
            corpus=ModelCorpusPaths(
                lemmas=tmp_path / "lemmas-en.parquet",
                cohort=tmp_path / "notes.parquet",
                candidates=tmp_path / "candidates.json",
                lexicon=tmp_path / "lexicon.json",
                split=tmp_path / "splits.parquet",
            ),
            settings=tmp_path / "settings.json",
            matrix=tmp_path / "matrix.json",
            refinement=tmp_path / "refinement.json",
            model=tmp_path / "model",
            predictions=tmp_path / "predictions.parquet",
            manifest=tmp_path / "manifest.json",
            costs=tmp_path / "costs.json",
        ),
        row_id="row",
        fold=0,
        gpus=gpus,
        log=tmp_path / "train.log",
    )
    assert code is ExitCode.OK
    assert execute.call_args.kwargs["cuda_visible_devices"] == expected
    assert os.environ["CUDA_VISIBLE_DEVICES"] == expected
    assert execute.call_args.kwargs["cuda_device_order"] == "PCI_BUS_ID"
    assert execute.call_args.kwargs["paths"].costs == tmp_path / "costs.json"


@pytest.mark.parametrize("phase", ["input", "normalization"])
def test_invalid_preparation_is_refused_before_gpu_monitor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase: str
) -> None:
    """Chybný lexikon i slovník normalizace se odmítnou před otevřením GPU okna."""
    inputs = training_inputs(
        tmp_path,
        tuned=TextPreprocessing.NORMALIZED
        if phase == "normalization"
        else TextPreprocessing.NONE,
        ablation=Ablation.STRIP if phase == "input" else None,
    )
    monitor = Mock(
        side_effect=AssertionError("Neplatná příprava nesmí otevřít GPU okno.")
    )
    monkeypatch.setattr(nvml_gpu, "gpu_monitor", monitor)

    code = (
        _run(_corpus(inputs, lexicon=tmp_path / "missing-lexicon.json"))
        if phase == "input"
        else _run(_corpus(inputs, candidates=tmp_path / "missing-candidates.json"))
    )

    assert code is ExitCode.REFUSED
    assert _existing(inputs) == []
    monitor.assert_not_called()


def test_training_manifest_records_nonconvergence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nekonvergence skutečného fitu se propíše do jediného trvalého záznamu v manifestu."""
    original = sklearn_families.classifier_estimator
    monkeypatch.setattr(
        sklearn_families,
        "classifier_estimator",
        lambda family, seed, scratch: original(family, seed, scratch).set_params(
            max_iter=1
        ),
    )
    params = {k: v for k, v in BEST_PARAMS.items() if not k.startswith("nb_svm.")} | {
        "branch": "word/linear_svm",
        "linear_svm.C": 1.0,
        "linear_svm.class_weight": None,
    }
    paths = training_inputs(tmp_path, params=params)

    assert _run(paths) is ExitCode.OK
    assert _manifest(paths).converged is False


def test_training_refuses_config_without_parameters(tmp_path: Path) -> None:
    """Chybějící povinné parametry zastaví běh před vznikem výstupů."""
    inputs = training_inputs(tmp_path)
    config = json.loads(inputs.refinement.read_text(encoding="utf-8"))
    del config["best_params"]
    inputs.refinement.write_text(json.dumps(config), encoding="utf-8")
    assert _run(inputs) is ExitCode.REFUSED
    assert _existing(inputs) == []


@pytest.mark.parametrize("lemmatized", [False, True])
def test_lemmatized_training_reads_lemma_table(
    tmp_path: Path, *, lemmatized: bool
) -> None:
    """Manifest oddělí otisk kohorty a čtených lemmat; model se učí zvolený text."""
    paths = training_inputs(
        tmp_path, ablation=Ablation.LEMMATIZED if lemmatized else None
    )
    notes = ParquetNoteTable(paths.corpus.cohort).read()
    ParquetNoteTable(paths.corpus.lemmas).write(
        replace(
            note,
            text="positivelemma"
            if note.has_label(Diagnosis.DIABETES)
            else "negativelemma",
        )
        for note in notes
    )
    assert _run(paths) is ExitCode.OK
    manifest = RunManifest.model_validate_json(paths.manifest.read_bytes())
    assert (
        manifest.dataset_sha256
        == hashlib.sha256(paths.corpus.cohort.read_bytes()).hexdigest()
    )
    assert manifest.lemmas_sha256 == (
        hashlib.sha256(paths.corpus.lemmas.read_bytes()).hexdigest()
        if lemmatized
        else None
    )
    if lemmatized:
        classified = (
            BranchModelDirectory(paths.model)
            .load()
            .classify(["positivelemma", "negativelemma"])
        )
        assert [row[Diagnosis.DIABETES].predicted for row in classified] == [
            True,
            False,
        ]


@pytest.mark.parametrize(
    "problem", ["unknown", "missing_branch", "missing_param", "extra", "min_df"]
)
def test_invalid_fixed_parameters_are_refused(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, problem: str
) -> None:
    """Chybná identita, neúplné klíče a prázdný slovník se odmítnou jako vstup."""
    params = BEST_PARAMS.copy()
    if problem == "unknown":
        params["branch"] = "foreign/nb_svm"
    elif problem == "missing_branch":
        del params["branch"]
    elif problem == "missing_param":
        del params["nb_svm.C"]
    elif problem == "extra":
        params["extra"] = 1
    else:
        params["word.min_df"] = 10000
    paths = training_inputs(tmp_path, params=params)
    assert _run(paths) is ExitCode.REFUSED
    message = {
        "unknown": "Pevné parametry musí určit známou větev.",
        "missing_branch": "Nejlepší parametry musí patřit vítězné větvi kontroly.",
        "missing_param": "Pevné parametry musí obsahovat právě klíče větve.",
        "extra": "Pevné parametry musí obsahovat právě klíče větve.",
        "min_df": "Parametry nebo trénovací slovník větve nejsou platné:",
    }[problem]
    assert message in caplog.text
    assert _existing(paths) == []


@pytest.mark.parametrize(
    "row_id", ["en-classical", "en-classical-strip", "en-networks"]
)
def test_repository_training_config_over_synthetic_corpus(
    tmp_path: Path, row_id: str
) -> None:
    """Pevné best_params z repa natrénují skutečný syntetický korpus pěti diagnóz."""
    stage = "networks" if row_id == "en-networks" else "classical"
    if stage == "networks":
        pytest.importorskip("torch")
    plans, tables = repository_source()
    notes = input_notes(
        plans, {row["note_id"]: row["text"] for row in tables["discharge"]}, Language.EN
    )
    paths = training_inputs(tmp_path)
    ParquetNoteTable(paths.corpus.cohort).write(notes)
    write_split(paths.corpus.split, notes, folds=5, seed=0)
    paths = replace(
        paths,
        settings=REPOSITORY / "config/training_synthetic.json",
        matrix=REPOSITORY / "config/matrix.json",
        refinement=REPOSITORY / f"results/refinement/{stage}_manifest.json",
        stage=REPOSITORY / f"config/stage_{stage}.json",
    )
    assert _run(paths, row_id=row_id) is ExitCode.OK
    manifest = _manifest(paths)
    rows = ParquetPredictionTable(paths.predictions).read()
    test = ParquetSplitTable(paths.corpus.split).read().split.holdout(notes, 0).test
    assert len(rows) == 5 * len(test)
    assert (
        manifest.parameters
        == json.loads(paths.refinement.read_text(encoding="utf-8"))["best_params"]
    )
    assert manifest.validation_parts == 3
    assert (manifest.row_id, manifest.fold, manifest.stage, manifest.tuning_trials) == (
        row_id,
        0,
        stage,
        20,
    )
    assert manifest.ablation == (
        Ablation.STRIP if row_id == "en-classical-strip" else None
    )
    assert manifest.input.strip_diagnostic_sections == (row_id == "en-classical-strip")
    assert (manifest.diagnostic_strip is not None) == (row_id == "en-classical-strip")
    assert manifest.input.text_preprocessing is TextPreprocessing.DICTIONARY
    assert (
        manifest.refinement_sha256
        == hashlib.sha256(paths.refinement.read_bytes()).hexdigest()
    )
    assert (
        manifest.config_sha256
        == hashlib.sha256(paths.settings.read_bytes()).hexdigest()
    )
    if stage == "classical":
        assert manifest.parameters == CLASSICAL_WINNER_PARAMS
        assert manifest.best_epoch is None
    assert manifest.stage_config_sha256 == file_sha256(paths.stage)


@pytest.mark.parametrize("stage", [word2vec_stage_config(), network_stage_config()])
def test_train_then_infer_embedding_and_network(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, stage: StageTuningConfig
) -> None:
    """Obě rodiny se uloží, inferují jednou na zprávu a zaznamenají své knihovny."""
    caplog.set_level(logging.INFO, logger="mediparse.application.model_training_run")
    if stage.network is not None:
        pytest.importorskip("torch")
    paths = training_inputs(
        tmp_path,
        params=stage.branches[0].default_params(),
        tuned=TextPreprocessing.DICTIONARY,
        stage=_write_stage(tmp_path, stage),
        stage_name="embeddings" if stage.network is None else "networks",
    )
    assert _run(paths) is ExitCode.OK
    manifest = _manifest(paths)
    assert logged(caplog, "mediparse.application.model_training_run") == [
        _expected_training_log(paths, manifest.best_epoch)
    ]
    if stage.network is None:
        assert "gensim" in manifest.environment.packages
        assert manifest.best_epoch is None
    else:
        assert {"torch", "transformers"} <= manifest.environment.packages.keys()
        assert manifest.best_epoch in range(1, stage.network.epochs + 1)
    inference = paths.predictions.with_name("inference.parquet")
    costs = tmp_path / "inference.json"
    assert (
        model_inference.run(
            revision=fixed_revision,
            threads=2,
            device="cpu",
            paths=InferencePaths(
                cohort=paths.corpus.cohort,
                lemmas=paths.corpus.lemmas,
                training_manifest=paths.manifest,
                protocol=REPOSITORY_MEASUREMENT_PROTOCOL,
                manifest=tmp_path / "inference_manifest.json",
                lexicon=paths.corpus.lexicon,
                model=paths.model,
                predictions=paths.predictions,
                inference=inference,
                costs=costs,
            ),
            package_energy=WindowsPackageEnergy(powershell=tmp_path / "missing"),
            environ={},
            cuda_visible_devices="",
            cuda_device_order=None,
        )
        is ExitCode.OK
    )
    expected = ParquetPredictionTable(paths.predictions).read()
    assert ParquetPredictionTable(inference).read() == expected
    assert InferenceCosts.model_validate_json(costs.read_bytes()).batch.notes == len({
        row.note_id for row in expected
    })
    assert manifest.thresholds == BranchModelDirectory(paths.model).load().thresholds


def test_unsupported_branch_is_refused_before_corpus_and_hardware(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Nepodporovaná větev se odmítne přesnou hláškou ještě před drahým I/O."""
    stage = load_stage_config(REPOSITORY / "config/stage_classical.json")
    branch = next(b for b in stage.branches if b.name == "word/lightgbm_lsa")
    paths = training_inputs(tmp_path, params=branch.default_params())
    read = Mock(side_effect=AssertionError("Korpus se nesmí načítat."))
    observe = Mock(side_effect=AssertionError("HW okno se nesmí otevřít."))
    monkeypatch.setattr(model_training.FileModelCorpora, "load", read)
    monkeypatch.setattr(model_training.MonitoredHardware, "observe", observe)
    assert _run(paths) is ExitCode.REFUSED
    assert logged(caplog, "mediparse.entrypoints.cli") == [
        "Větev word/lightgbm_lsa zatím nemá trénink evaluace."
    ]
    read.assert_not_called()
    observe.assert_not_called()


def test_word2vec_does_not_require_unused_encoder_devices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Word2vec z produkčního stupně neověřuje CUDA nepoužitých encoderů."""
    stage_path = REPOSITORY / "config/stage_embeddings.json"
    stage = load_stage_config(stage_path)
    branch = next(b for b in stage.branches if b.name == "word2vec/linear_svm")
    params = branch.default_params() | {"word2vec.epochs": 1, "word2vec.vector_size": 7}
    paths = training_inputs(
        tmp_path, params=params, stage=stage_path, stage_name="embeddings"
    )
    require = Mock(side_effect=AssertionError("Word2vec nepotřebuje CUDA ani torch."))
    monkeypatch.setattr(package_versions, "require_device", require)
    assert _run(paths) is ExitCode.OK
    packages = _manifest(paths).environment.packages
    assert "gensim" in packages
    assert (
        not {
            "torch",
            "transformers",
            "tokenizers",
            "optuna",
            "lightgbm",
            "fasttext",
            "joblib",
        }
        & packages.keys()
    )
    require.assert_not_called()


@pytest.mark.parametrize("problem", ["row", "stage_digest"])
def test_training_refuses_foreign_refinement_or_unknown_row(
    tmp_path: Path, problem: str
) -> None:
    """Neznámý řádek a doladění jiného configu nevyrobí model."""
    paths = training_inputs(tmp_path)
    if problem == "stage_digest":
        manifest = json.loads(paths.refinement.read_bytes())
        manifest["stage_config_sha256"] = "f" * 64
        paths.refinement.write_text(json.dumps(manifest), encoding="utf-8")
    assert (
        _run(paths, row_id="missing" if problem == "row" else "row") is ExitCode.REFUSED
    )
    assert _existing(paths) == []


@pytest.mark.parametrize("mismatch", [None, "dataset_sha256", "split_sha256"])
def test_training_checks_same_refinement_data(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, mismatch: str | None
) -> None:
    """Doladění stejného korpusu a splitu projde; každý cizí otisk zastaví fit."""
    paths = training_inputs(tmp_path, refinement_data="same")
    manifest = json.loads(paths.refinement.read_bytes())
    manifest.update(
        dataset_sha256=file_sha256(paths.corpus.cohort),
        split_sha256=ParquetSplitTable(paths.corpus.split).read().split.sha256(),
    )
    if mismatch is not None:
        manifest[mismatch] = "f" * 64
    paths.refinement.write_text(json.dumps(manifest), encoding="utf-8")
    assert _run(paths) is (ExitCode.OK if mismatch is None else ExitCode.REFUSED)
    if mismatch is not None:
        assert _existing(paths) == []
        assert f"Manifest doladění neodpovídá tréninku: {mismatch}." in caplog.text


def test_training_costs_carry_written_manifest_digest(tmp_path: Path) -> None:
    """Náklady ukazují na skutečné bajty manifestu po jeho zápisu."""
    paths = training_inputs(tmp_path, separable_notes(PATIENTS))
    assert _run(paths) is ExitCode.OK
    costs = TrainingCosts.model_validate_json(paths.costs.read_bytes())
    assert (
        costs.training_manifest_sha256
        == hashlib.sha256(paths.manifest.read_bytes()).hexdigest()
    )


@pytest.mark.parametrize("stale_lemmas", [False, True])
def test_czech_and_english_rows_share_split(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, *, stale_lemmas: bool
) -> None:
    """Karanténa nemění split, český model čte lemmata správného překladu."""
    en_root, cs_root = tmp_path / "en", tmp_path / "cs"
    en_root.mkdir()
    cs_root.mkdir()
    en = training_inputs(en_root)
    original = ParquetNoteTable(en.corpus.cohort).read()
    cs = training_inputs(cs_root, original[:-1], language=Language.CS)
    cs = replace(cs, corpus=replace(cs.corpus, split=en.corpus.split))
    ParquetNoteTable(cs.corpus.cohort).write(
        replace(note, language=Language.CS, text="zpráva") for note in original[:-1]
    )
    ParquetNoteTable(cs.corpus.lemmas).write(
        replace(
            note,
            language=Language.CS,
            text="positivelemma"
            if note.has_label(Diagnosis.DIABETES)
            else "negativelemma",
        )
        for note in original[:-1]
    )
    source = cs.corpus.cohort
    if stale_lemmas:
        source = cs_root / "before-quarantine.parquet"
        ParquetNoteTable(source).write(
            replace(note, language=Language.CS, text="zpráva") for note in original
        )
    write_lemma_manifest(
        cs_root / "lemmatization.json",
        source,
        cs.corpus.lemmas,
        Language.CS,
    )
    if stale_lemmas:
        assert _run(cs) is ExitCode.REFUSED
        assert "source_sha256" in caplog.text
        return
    assert _run(en) is ExitCode.OK
    assert _run(cs) is ExitCode.OK
    english, czech = _manifest(en), _manifest(cs)
    assert english.split_sha256 == czech.split_sha256
    assert english.dataset_sha256 != czech.dataset_sha256
    assert czech.language is Language.CS
    assert czech.text_normalization is None
    assert (
        czech.lemmas_sha256 == hashlib.sha256(cs.corpus.lemmas.read_bytes()).hexdigest()
    )
    classified = (
        BranchModelDirectory(cs.model)
        .load()
        .classify(["positivelemma", "negativelemma"])
    )
    assert [row[Diagnosis.DIABETES].predicted for row in classified] == [True, False]


@pytest.mark.parametrize("refinement_data", ["foreign", "same"])
def test_training_refuses_refinement_of_other_language(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    refinement_data: Literal["same", "foreign"],
) -> None:
    """Jazyk se hlídá i při syntetickém tréninku s cizím korpusem doladění."""
    paths = training_inputs(
        tmp_path, language=Language.CS, refinement_data=refinement_data
    )
    body = json.loads(paths.refinement.read_bytes())
    body["language"] = "en"
    paths.refinement.write_text(json.dumps(body), encoding="utf-8")
    assert _run(paths) is ExitCode.REFUSED
    assert "language" in caplog.text
    assert _existing(paths) == []


def test_czech_training_refuses_other_lemmas(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Doladění stejného korpusu musí znát i právě používaná lemmata."""
    paths = training_inputs(tmp_path, language=Language.CS, refinement_data="same")
    body = json.loads(paths.refinement.read_bytes())
    body["lemmas_sha256"] = "f" * 64
    paths.refinement.write_text(json.dumps(body), encoding="utf-8")
    assert _run(paths) is ExitCode.REFUSED
    assert "lemmas_sha256" in caplog.text
    assert _existing(paths) == []


def test_training_refuses_notes_of_other_language(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Anglický trénink odmítne české zprávy před zápisem výstupů."""
    paths = training_inputs(tmp_path)
    notes = ParquetNoteTable(paths.corpus.cohort).read()
    ParquetNoteTable(paths.corpus.cohort).write(
        replace(note, language=Language.CS) for note in notes
    )
    assert _run(paths) is ExitCode.REFUSED
    assert "požadovaný jazyk korpusu je en" in caplog.text
    assert _existing(paths) == []


@pytest.mark.parametrize("provenance", [False, True])
def test_training_paths_preserve_czech_provenance(*, provenance: bool) -> None:
    """Volitelné manifesty pravidla se předají korpusu a bez klíčů zůstanou None."""
    inputs = {
        name: f"D/{name}"
        for name in (
            "cohort",
            "lemmas",
            "candidates",
            "lexicon",
            "split",
            "settings",
            "refinement",
            "stage",
        )
    }
    if provenance:
        inputs.update(
            translation="R/translation.json", lemmatization="R/lemmatization.json"
        )
    outputs = {
        name: f"O/{name}" for name in ("model", "predictions", "manifest", "costs")
    }
    paths = TrainingPaths.of(inputs, outputs, {"matrix": "config/matrix.json"})
    assert paths.corpus.translation == (
        Path("R/translation.json") if provenance else None
    )
    assert paths.corpus.lemmatization == (
        Path("R/lemmatization.json") if provenance else None
    )


@pytest.mark.parametrize(
    ("language", "ablation"),
    [(Language.CS, None), (Language.EN, Ablation.LEMMATIZED)],
    ids=["cs-main", "en-lemmatized"],
)
def test_lemmatized_training_accepts_same_refinement_data(
    tmp_path: Path, language: Language, ablation: Ablation | None
) -> None:
    """Shodné doladění přijme česká lemmata i anglickou ablaci s jiným vstupem."""
    paths = training_inputs(
        tmp_path, language=language, ablation=ablation, refinement_data="same"
    )
    if language is Language.EN:
        ParquetNoteTable(paths.corpus.lemmas).write(
            ParquetNoteTable(paths.corpus.cohort).read()
        )
    digest = hashlib.sha256(paths.corpus.lemmas.read_bytes()).hexdigest()
    refinement = json.loads(paths.refinement.read_bytes())
    assert refinement["lemmas_sha256"] == (digest if language is Language.CS else None)
    assert _run(paths) is ExitCode.OK
    assert _manifest(paths).lemmas_sha256 == digest


def _dictionary_refinement(paths: TrainingPaths) -> dict[str, object]:
    normalization = load_text_normalization(paths.corpus.candidates, variants=True)
    return {
        "text_preprocessing": dict.fromkeys(("word", "char"), "dictionary"),
        "text_normalization": dict.fromkeys(
            ("word", "char"), normalization.model_dump(mode="json")
        ),
    }


def _lemma_refinement(paths: TrainingPaths) -> dict[str, object]:
    return {
        "lemmas_sha256": hashlib.sha256(paths.corpus.lemmas.read_bytes()).hexdigest()
    }


@pytest.mark.parametrize(
    ("language", "changes", "field"),
    [
        (Language.EN, _dictionary_refinement, "text_preprocessing"),
        (Language.CS, _lemma_refinement, "lemmas_sha256"),
    ],
)
def test_training_refuses_refinement_of_other_text_form(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    language: Language,
    changes: Callable[[TrainingPaths], dict[str, object]],
    field: str,
) -> None:
    """Doladění jiné podoby se odmítne s označením rozdílného pole."""
    paths = training_inputs(
        tmp_path, language=language, text_form=TextForm.ORIGINAL, refinement_data="same"
    )
    body = json.loads(paths.refinement.read_bytes())
    paths.refinement.write_text(json.dumps(body | changes(paths)), encoding="utf-8")
    assert _run(paths) is ExitCode.REFUSED
    assert field in caplog.text


def test_original_czech_training_uses_no_lemmas(tmp_path: Path) -> None:
    """Původní čeština používá odpovídající doladění a nenese otisk lemmat."""
    paths = training_inputs(
        tmp_path,
        language=Language.CS,
        text_form=TextForm.ORIGINAL,
        refinement_data="same",
    )
    assert _run(paths) is ExitCode.OK
    assert _manifest(paths).input.lemmatized is False
    assert _manifest(paths).lemmas_sha256 is None
