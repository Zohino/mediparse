"""Adresář modelu: striktní metadata JSON, bezpečné váhy a estimátory skops."""

from __future__ import annotations

import zipfile
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Literal, Self, cast

import skops.io as sio
from gensim.models import KeyedVectors
from pydantic import BaseModel, ConfigDict, Field, model_validator
from safetensors import SafetensorError
from safetensors.numpy import load_file, save_file
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from skops.io.exceptions import UntrustedTypesFoundException

from mediparse.domain.clinical_text import TextNormalization
from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.evaluation import Classification, classify_scores
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.tuning import MaxF1, ParamValue
from mediparse.infrastructure.branch_model import (
    BranchModel,
    MultiResCnnModel,
    TfidfModel,
    Word2VecModel,
)
from mediparse.infrastructure.complement_nb import ComplementNbLogOdds
from mediparse.infrastructure.input_file import parse_file
from mediparse.infrastructure.nb_svm import NbSvmClassifier
from mediparse.infrastructure.tfidf_text import TRUSTED_FUNCTIONS
from mediparse.infrastructure.word2vec import Word2VecFeatures

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from sklearn.base import BaseEstimator


TRUSTED_TYPES = (
    *TRUSTED_FUNCTIONS,
    "mediparse.infrastructure.nb_svm.NbSvmClassifier",
    "mediparse.infrastructure.complement_nb.ComplementNbLogOdds",
)
CLASSIFIERS = (ComplementNbLogOdds, LogisticRegression, LinearSVC, NbSvmClassifier)


class SavedBranchModel(BaseModel):
    """Metadata a přesný tvar uložené rodiny."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    kind: Literal["tfidf", "word2vec", "multirescnn"]
    branch: str
    thresholds: dict[Diagnosis, Annotated[float, Field(allow_inf_nan=False)]]
    normalization: TextNormalization | None
    params: dict[str, ParamValue] | None = None
    vocabulary: dict[str, int] | None = None
    words: list[str] | None = None

    @model_validator(mode="after")
    def _kind_fields(self) -> Self:
        if self.thresholds.keys() != frozenset(Diagnosis):
            msg = "Uložené prahy musí obsahovat všech pět diagnóz."
            raise ValueError(msg)
        present = {
            name
            for name in ("params", "vocabulary", "words")
            if getattr(self, name) is not None
        }
        expected = {
            "tfidf": set(),
            "word2vec": {"words"},
            "multirescnn": {"params", "vocabulary"},
        }
        if present != expected[self.kind]:
            msg = "Pole uloženého modelu neodpovídají jeho druhu."
            raise ValueError(msg)
        return self


@dataclass(frozen=True)
class ThresholdedClassifier:
    """Skórovací model s validačními prahy pěti diagnóz."""

    model: BranchModel
    thresholds: Mapping[Diagnosis, MaxF1]

    def classify(
        self, texts: Sequence[str]
    ) -> tuple[Mapping[Diagnosis, Classification], ...]:
        """Klasifikuje každou zprávu pro pět diagnóz.

        Returns:
            Klasifikace v pořadí textů.
        """
        return classify_scores(self.model.scores(texts), self.thresholds)


@dataclass(frozen=True)
class BranchModelDirectory:
    """Uložení modelu bez pickle a spustitelných cizích typů."""

    path: Path
    device: str = "cpu"

    def save(self, model: BranchModel, thresholds: Mapping[Diagnosis, MaxF1]) -> None:
        """Zapíše metadata, případné váhy a estimátory do adresáře."""
        self.path.mkdir(parents=True, exist_ok=True)
        common = {
            "branch": model.branch,
            "thresholds": {d: value.threshold for d, value in thresholds.items()},
            "normalization": model.normalization,
        }
        match model:
            case TfidfModel():
                metadata = SavedBranchModel.model_validate(common | {"kind": "tfidf"})
                self._save_sklearn(model.classifiers, vectorizer=model.vectorizer)
            case Word2VecModel():
                metadata = SavedBranchModel.model_validate(
                    common
                    | {"kind": "word2vec", "words": model.features.vectors.index_to_key}
                )
                save_file(
                    {"vectors": model.features.vectors.vectors},
                    self.path / "weights.safetensors",
                )
                self._save_sklearn(model.classifiers, scaler=model.features.scaler)
            case MultiResCnnModel():
                metadata = SavedBranchModel.model_validate(
                    common
                    | {
                        "kind": "multirescnn",
                        "params": {
                            k: v
                            for k, v in model.model.get_params().items()
                            if k != "device"
                        },
                        "vocabulary": model.model.vocabulary_,
                    }
                )
                save_file(model.model.export_state(), self.path / "weights.safetensors")
        (self.path / "model.json").write_text(
            metadata.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )

    def _save_sklearn(
        self, classifiers: Mapping[Diagnosis, BaseEstimator], **features: object
    ) -> None:
        sio.dump(
            {
                **features,
                "classifiers": {d.value: model for d, model in classifiers.items()},
            },
            self.path / "sklearn.skops",
        )

    def load(self) -> ThresholdedClassifier:
        """Ověří metadata a bezpečně obnoví pouze podporované části.

        Returns:
            Klasifikátor s uloženými prahy.

        Raises:
            InvalidInputError: Soubor chybí, je poškozený nebo má nepodporovaný tvar.
        """
        metadata = parse_file(
            self.path / "model.json", SavedBranchModel.model_validate_json
        )
        try:
            model = self._load_model(metadata)
        except (
            OSError,
            zipfile.BadZipFile,
            UntrustedTypesFoundException,
            SafetensorError,
            KeyError,
            ValueError,
            TypeError,
        ) as error:
            msg = f"Model {self.path} nelze bezpečně načíst: {error}"
            raise InvalidInputError(msg) from error
        # JSON ukládá jen prahy; hodnota F1 se při inferenci nepoužívá ani nereportuje.
        return ThresholdedClassifier(
            model,
            {d: MaxF1(0.0, threshold) for d, threshold in metadata.thresholds.items()},
        )

    def _load_model(self, metadata: SavedBranchModel) -> BranchModel:
        if metadata.kind == "multirescnn":
            from mediparse.infrastructure.multirescnn import MultiResCnnClassifier

            state = load_file(self.path / "weights.safetensors")
            model = MultiResCnnClassifier.restore(
                cast("dict[str, ParamValue]", metadata.params),
                cast("dict[str, int]", metadata.vocabulary),
                state,
                self.device,
            )
            return MultiResCnnModel(
                metadata.branch,
                model,
                metadata.normalization,
                converged=True,
                best_epoch=None,
            )
        archive = sio.load(self.path / "sklearn.skops", trusted=list(TRUSTED_TYPES))
        classifiers = _classifiers(archive)
        if metadata.kind == "tfidf":
            if not isinstance(archive.get("vectorizer"), TfidfVectorizer):
                msg = "Model neobsahuje TF-IDF vectorizer."
                raise InvalidInputError(msg)
            return TfidfModel(
                metadata.branch,
                archive["vectorizer"],
                classifiers,
                converged=True,
                normalization=metadata.normalization,
            )
        if not isinstance(archive.get("scaler"), StandardScaler):
            msg = "Model neobsahuje standardizaci word2vec."
            raise InvalidInputError(msg)
        state = load_file(self.path / "weights.safetensors")
        matrix = state["vectors"]
        if (
            matrix.ndim != 2  # ruff: ignore[magic-value-comparison]
            or matrix.shape[0] != len(cast("list[str]", metadata.words))
            or matrix.shape[1] != archive["scaler"].n_features_in_
        ):
            msg = "Tvar vektorů word2vec neodpovídá slovníku a standardizaci."
            raise InvalidInputError(msg)
        vectors = KeyedVectors(vector_size=matrix.shape[1])
        vectors.add_vectors(cast("list[str]", metadata.words), matrix)
        return Word2VecModel(
            metadata.branch,
            Word2VecFeatures(vectors, archive["scaler"]),
            metadata.normalization,
            classifiers,
            converged=True,
        )


def _classifiers(archive: object) -> dict[Diagnosis, BaseEstimator]:
    if not isinstance(archive, dict) or not isinstance(
        archive.get("classifiers"), dict
    ):
        msg = "Model neobsahuje slovník klasifikátorů."
        raise InvalidInputError(msg)
    models = archive["classifiers"]
    if models.keys() != {d.value for d in Diagnosis} or not all(
        isinstance(model, CLASSIFIERS) for model in models.values()
    ):
        msg = "Model musí obsahovat pět podporovaných klasifikátorů."
        raise InvalidInputError(msg)
    return {Diagnosis(d): model for d, model in models.items()}
