"""Bezpečné načítání modelů evaluace a přesná reprodukce skóre."""

from __future__ import annotations

import functools
import json
from typing import TYPE_CHECKING
from unittest.mock import Mock

import numpy as np
import pytest
import skops.io as sio
from safetensors.numpy import save_file
from sklearn.dummy import DummyClassifier

from mediparse.domain.clinical_text import TextNormalization
from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.scoring_model import ScorePrecision
from mediparse.infrastructure.branch_model import (
    MultiResCnnModel,
    TfidfModel,
    Word2VecModel,
    WordNgramModel,
)
from mediparse.infrastructure.branch_model_file import (
    BranchModelDirectory,
    ThresholdedClassifier,
)
from tests.branch_support import branch_training
from tests.model_support import SEPARABLE_VOCABULARY

if TYPE_CHECKING:
    from pathlib import Path

    from mediparse.infrastructure.branch_model import BranchModel


type SavedBranch = tuple[BranchModelDirectory, BranchModel, list[str]]


@pytest.fixture(
    params=["word/nb_svm", "char_wb/nb_svm", "w2v/linear_svm", "tok/multirescnn"]
)
def saved_branch(request: pytest.FixtureRequest, tmp_path: Path) -> SavedBranch:
    """Uloží model s normalizací a vrátí jeho živou podobu.

    Returns:
        Úložiště, model a testovací texty.
    """
    name = request.param
    if name == "tok/multirescnn":
        pytest.importorskip("torch")
    normalization = TextNormalization(
        acronyms={"T2DM": "diabetes"}, variants={"fractur": "fracture"}
    )
    model, _, _, _, _ = branch_training(name, tmp_path, normalization)
    store = BranchModelDirectory(tmp_path / "nested" / "model")
    store.save(model, dict.fromkeys(Diagnosis, 0.3))
    return store, model, ["T2DM insulin", "fractur cast", "diabetes clinic"]


def test_saved_branch_classifies_like_trained(saved_branch: SavedBranch) -> None:
    """Uložení včetně normalizace zachovává skóre bitově a prahy včetně rovnosti."""
    store, model, texts = saved_branch
    loaded = store.load()
    assert loaded.precision is (
        ScorePrecision.SINGLE
        if model.branch == "tok/multirescnn"
        else ScorePrecision.DOUBLE
    )
    if isinstance(model, WordNgramModel):
        assert {path.name for path in store.path.iterdir()} == {
            "model.json",
            "weights.safetensors",
        }
    expected = model.scores(texts)
    actual = loaded.classify(texts)
    for d in Diagnosis:
        assert np.array_equal(expected[d], [item[d].score for item in actual])
        assert [item[d].predicted for item in actual] == [
            score >= 0.3 for score in expected[d]
        ]


def test_load_refuses_missing_directory(tmp_path: Path) -> None:
    """Chybějící adresář je neplatný vstup."""
    with pytest.raises(InvalidInputError):
        BranchModelDirectory(tmp_path / "missing").load()


@pytest.mark.parametrize("file", ["model.json", "weights.safetensors", "sklearn.skops"])
def test_load_refuses_missing_file(saved_branch: SavedBranch, file: str) -> None:
    """Každý druh vyžaduje své soubory."""
    store, _, _ = saved_branch
    path = store.path / file
    if not path.exists():
        pytest.skip("Druh soubor nepoužívá.")
    path.unlink()
    with pytest.raises(InvalidInputError):
        store.load()


@pytest.mark.parametrize(
    ("saved_branch", "file"),
    [("word/nb_svm", "sklearn.skops"), ("char_wb/nb_svm", "weights.safetensors")],
    indirect=["saved_branch"],
)
def test_load_refuses_foreign_model_file(saved_branch: SavedBranch, file: str) -> None:
    """Pozůstatek jiného druhu modelu nesmí zkreslit měřenou velikost."""
    store, _, _ = saved_branch
    (store.path / file).touch()
    with pytest.raises(InvalidInputError, match=file):
        store.load()


def test_load_accepts_snakemake_timestamp(saved_branch: SavedBranch) -> None:
    """Pomocný soubor Snakemake nebrání načtení platného modelu."""
    store, model, texts = saved_branch
    (store.path / ".snakemake_timestamp").touch()
    assert store.load().model.scores(texts) == model.scores(texts)


def test_load_refuses_invalid_metadata(saved_branch: SavedBranch) -> None:
    """Neznámý druh ani chybějící pole metadata nepřijmou."""
    store, _, _ = saved_branch
    path = store.path / "model.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    required = {
        "tfidf": "normalization",
        "word2vec": "words",
        "multirescnn": "params",
        "word_ngrams": "ngram_max",
    }
    del data[required[data["kind"]]]
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(InvalidInputError):
        store.load()
    data["kind"] = "foreign"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(InvalidInputError):
        store.load()


@pytest.mark.parametrize(
    ("saved_branch", "damage"),
    [
        ("word/nb_svm", "rows"),
        ("word/nb_svm", "order"),
        ("word/nb_svm", "dtype"),
        ("word/nb_svm", "word_keys"),
        ("word/nb_svm", "duplicate_keys"),
        ("word/nb_svm", "unknown_weights"),
        ("word/nb_svm", "intercept_length"),
        ("char_wb/nb_svm", "rows"),
        ("w2v/linear_svm", "rows"),
        ("tok/multirescnn", "rows"),
    ],
    indirect=["saved_branch"],
)
def test_load_refuses_wrong_weights(saved_branch: SavedBranch, damage: str) -> None:
    """Chybná reprezentace nebo rozměry vah se odmítnou."""
    store, model, _ = saved_branch
    if isinstance(model, WordNgramModel):
        keys = model.ngrams.keys.copy()
        weights = model.ngrams.weights.copy()
        intercepts = model.ngrams.intercepts
        if damage == "rows":
            weights = weights[:-1]
        elif damage == "order":
            keys[-2:] = keys[-2:][::-1]
        elif damage == "dtype":
            keys = keys.astype(np.float64)
        elif damage == "word_keys":
            keys += 1
        elif damage == "duplicate_keys":
            keys[-1] = keys[-2]
        elif damage == "unknown_weights":
            weights[0, 0] = 1
        else:
            intercepts = intercepts[:-1]
        save_file(
            {"keys": keys, "weights": weights, "intercepts": intercepts},
            store.path / "weights.safetensors",
        )
    elif isinstance(model, TfidfModel):
        sio.dump(
            {
                "vectorizer": "foreign",
                "classifiers": {d.value: m for d, m in model.classifiers.items()},
            },
            store.path / "sklearn.skops",
        )
    elif isinstance(model, MultiResCnnModel):
        state = model.model.export_state()
        state["output.weight"] = np.zeros((1, 1), dtype=np.float32)
        save_file(state, store.path / "weights.safetensors")
    else:
        save_file(
            {
                "vectors": np.zeros(
                    (
                        len(model.features.vectors.index_to_key) - 1,
                        model.features.vectors.vector_size,
                    ),
                    dtype=np.float32,
                )
            },
            store.path / "weights.safetensors",
        )
    with pytest.raises(InvalidInputError):
        store.load()


@pytest.mark.parametrize("damage", ["zip", "type", "partial", "preprocessor"])
def test_load_refuses_damaged_or_untrusted_sklearn(tmp_path: Path, damage: str) -> None:
    """Skops odmítne cizí typ i funkci uvnitř partialu nebo preprocessoru."""
    model, _, _, _, _ = branch_training("char_wb/nb_svm", tmp_path)
    store = BranchModelDirectory(tmp_path / "model")
    store.save(model, dict.fromkeys(Diagnosis, 0.3))
    path = store.path / "sklearn.skops"
    if damage == "zip":
        path.write_bytes(b"not a zip")
    elif damage == "type":
        sio.dump(TextNormalization(acronyms={}, variants={"fractur": "fracture"}), path)
    elif damage == "partial":
        sio.dump(functools.partial(strange_preprocessor), path)
    else:
        assert isinstance(model, TfidfModel)
        model.vectorizer.preprocessor = strange_preprocessor
        store.save(model, dict.fromkeys(Diagnosis, 0.3))
    with pytest.raises(
        InvalidInputError,
        match={
            "zip": "not a zip file",
            "type": "TextNormalization",
            "partial": "strange_preprocessor",
            "preprocessor": "strange_preprocessor",
        }[damage],
    ):
        store.load()


def strange_preprocessor(text: str) -> str:
    """Cizí funkce mimo seznam důvěryhodných typů.

    Returns:
        Nezměněný text.
    """
    return text


@pytest.mark.parametrize("name", ["w2v/linear_svm", "tok/multirescnn"])
@pytest.mark.parametrize("normalizes", [True, False])
def test_fit_and_inference_normalize_acronyms(
    name: str, tmp_path: Path, *, normalizes: bool
) -> None:
    """Zkratka je ekvivalentní názvu při fitu i inferenci, ablace je odliší."""
    if name == "tok/multirescnn":
        pytest.importorskip("torch")
    normalization = TextNormalization(acronyms={"T2DM": "diabetes"}, variants={})
    alias_vocabulary = (
        SEPARABLE_VOCABULARY[0].replace("diabetes", "T2DM"),
        SEPARABLE_VOCABULARY[1],
    )
    canonical, *_ = branch_training(name, tmp_path, normalization)
    alias, *_ = branch_training(name, tmp_path, normalization, alias_vocabulary)
    ablated, *_ = branch_training(name, tmp_path, None)
    texts = ["T2DM insulin", "diabetes insulin"]
    model = alias if normalizes else ablated
    store = BranchModelDirectory(tmp_path / str(normalizes))
    store.save(model, dict.fromkeys(Diagnosis, 0.3))
    for scored in (model, store.load().model):
        scores = scored.scores(texts)
        for diagnosis in Diagnosis:
            if normalizes:
                assert scores[diagnosis][0] == scores[diagnosis][1]
                assert scores[diagnosis] == canonical.scores(texts)[diagnosis]
            else:
                assert scores[diagnosis][0] != scores[diagnosis][1]


def test_loaded_model_exposes_only_measured_inference_state(
    saved_branch: SavedBranch,
) -> None:
    """Načtení poskytne skutečné prahy a nevytvoří diagnostiku neprovedeného tréninku."""
    store, _, _ = saved_branch
    loaded = store.load()
    assert all(type(value) is float for value in loaded.thresholds.values())
    assert not hasattr(loaded.model, "converged")
    assert not hasattr(loaded.model, "best_epoch")


@pytest.mark.parametrize(
    "problem", ["missing_diagnosis", "unknown_diagnosis", "extra_field"]
)
def test_metadata_requires_exact_thresholds_and_fields(
    saved_branch: SavedBranch, problem: str
) -> None:
    """JSON nepřijme chybějící či cizí diagnózu ani pole navíc."""
    store, _, _ = saved_branch
    path = store.path / "model.json"
    metadata = json.loads(path.read_text(encoding="utf-8"))
    if problem == "missing_diagnosis":
        del metadata["thresholds"]["ckd"]
    elif problem == "unknown_diagnosis":
        metadata["thresholds"]["foreign"] = 0.3
    else:
        metadata["foreign"] = 0.3
    path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(
        InvalidInputError, match="foreign" if problem == "extra_field" else "thresholds"
    ):
        store.load()


@pytest.mark.parametrize(
    "damage",
    [
        "missing_diagnosis",
        "foreign_estimator",
        "not_dictionary",
        "no_classifiers",
        "wrong_classifiers_type",
    ],
)
def test_load_refuses_invalid_classifier_archive(tmp_path: Path, damage: str) -> None:
    """Důvěryhodný archiv musí mít právě pět podporovaných klasifikátorů."""
    model, *_ = branch_training("char_wb/nb_svm", tmp_path)
    assert isinstance(model, TfidfModel)
    store = BranchModelDirectory(tmp_path / "model")
    store.save(model, dict.fromkeys(Diagnosis, 0.3))
    classifiers = {d.value: value for d, value in model.classifiers.items()}
    archive: object = {"vectorizer": model.vectorizer, "classifiers": classifiers}
    if damage == "missing_diagnosis":
        del classifiers["ckd"]
    elif damage == "foreign_estimator":
        classifiers["ckd"] = DummyClassifier()
    elif damage == "not_dictionary":
        archive = []
    elif damage == "no_classifiers":
        archive = {"vectorizer": model.vectorizer}
    else:
        archive = {"vectorizer": model.vectorizer, "classifiers": []}
    sio.dump(archive, store.path / "sklearn.skops")
    with pytest.raises(InvalidInputError, match="klasifikátor"):
        store.load()


def test_load_refuses_word2vec_without_scaler(tmp_path: Path) -> None:
    """Word2vec vyžaduje uloženou standardizaci, nikoli jen naučené vektory."""
    model, *_ = branch_training("w2v/linear_svm", tmp_path)
    assert isinstance(model, Word2VecModel)
    store = BranchModelDirectory(tmp_path / "model")
    store.save(model, dict.fromkeys(Diagnosis, 0.3))
    sio.dump(
        {"classifiers": {d.value: value for d, value in model.classifiers.items()}},
        store.path / "sklearn.skops",
    )
    with pytest.raises(InvalidInputError, match="standardizaci word2vec"):
        store.load()


def test_tfidf_keeps_normalization_only_in_vectorizer(tmp_path: Path) -> None:
    """TF-IDF metadata nemají druhou kopii normalizace z partialu vectorizeru."""
    normalization = TextNormalization(acronyms={"T2DM": "diabetes"}, variants={})
    model, *_ = branch_training("char_wb/nb_svm", tmp_path, normalization)
    store = BranchModelDirectory(tmp_path / "model")
    store.save(model, dict.fromkeys(Diagnosis, 0.3))
    path = store.path / "model.json"
    metadata = json.loads(path.read_text(encoding="utf-8"))
    assert metadata["normalization"] is None
    assert store.load().model.scores(["T2DM insulin"]) == model.scores([
        "diabetes insulin"
    ])
    metadata["normalization"] = normalization.model_dump(mode="json")
    path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(InvalidInputError, match="TF-IDF"):
        store.load()


def test_network_precision_is_available_without_torch() -> None:
    """Přesnost načteného obalu sítě nevyžaduje import torch."""
    assert (
        ThresholdedClassifier(MultiResCnnModel("b", Mock(), None), {}).precision
        is ScorePrecision.SINGLE
    )
