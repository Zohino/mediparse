"""Klasický model v scikit-learn: TF-IDF s lineárním SVM a skops."""

from __future__ import annotations

import zipfile
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Final, Literal

import skops.io as sio
from pydantic import Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.frozen import FrozenEstimator
from sklearn.model_selection import FixedThresholdClassifier, TunedThresholdClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from skops.io.exceptions import UntrustedTypesFoundException

from mediparse.domain.evaluation import Classification
from mediparse.domain.inputs import InvalidInputError
from mediparse.infrastructure.sklearn_split import threshold_splits
from mediparse.infrastructure.tfidf_text import (
    TRUSTED_FUNCTIONS,
    TfidfParameters,
    ensure_tokens,
    fit_converged,
    tfidf_vectorizer,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from mediparse.domain.clinical_text import (
        TextNormalization,
    )
    from mediparse.domain.identity import SubjectId
    from mediparse.domain.seed import Seed
    from mediparse.domain.training import TrainingConfig
    from mediparse.domain.tuning import ParamValue


class SvmParameters(TfidfParameters):
    """Parametry lineárního SVM nad sdílenou reprezentací TF-IDF."""

    analyzer: Literal["word", "char_wb"]
    c: Annotated[float, Field(gt=0)]
    class_weight: Literal["balanced"] | None


def svm_vectorizer(
    params: SvmParameters, normalization: TextNormalization | None
) -> TfidfVectorizer:
    """Sestaví TF-IDF z validovaných parametrů ladění nebo tréninku.

    Returns:
        Nenatrénovaný vektorizér se společným předzpracováním.
    """
    return tfidf_vectorizer(
        normalization,
        analyzer=params.analyzer,
        ngram_range=(params.ngram_min, params.ngram_max),
        min_df=params.min_df,
        max_df=params.max_df,
        sublinear_tf=params.sublinear_tf,
    )


def svm_estimator(params: SvmParameters, seed: Seed) -> LinearSVC:
    """Sestaví lineární SVM z validovaných parametrů.

    Returns:
        Nenatrénovaný estimator se seedem běhu.
    """
    return LinearSVC(C=params.c, class_weight=params.class_weight, random_state=seed)


@dataclass(frozen=True)
class SklearnClassifier:
    """Natrénované TF-IDF a SVM s prahem z vnitřní CV po pacientech."""

    model: FixedThresholdClassifier

    @property
    def threshold(self) -> float:
        """Konečný práh na škále rozhodovací funkce uloženého modelu."""
        return float(self.model.threshold)

    def classify(self, texts: Sequence[str]) -> tuple[Classification, ...]:
        """Určí label a rozhodovací skóre lineárního SVM v jednom průchodu.

        Returns:
            Klasifikace v pořadí textů; label je ``predict``, skóre ``decision_function``.
        """
        listed = list(texts)
        labels = self.model.predict(listed)
        scores = self.model.decision_function(listed)
        return tuple(
            Classification(bool(label), float(score))
            for label, score in zip(labels, scores, strict=True)
        )


@dataclass(frozen=True)
class TrainedSvm(SklearnClassifier):
    """Výsledek tréninku s konvergencí všech vnitřních fitů pro manifest."""

    converged: bool


ESTIMATOR: Final = "sklearn TfidfVectorizer+LinearSVC+FixedThresholdClassifier"


def _require_svm_shape(model: object, path: Path) -> None:
    """Odmítne archiv mimo podporovanou rodinu klasického modelu.

    Raises:
        InvalidInputError: Model nemá podporovaný tvar.
    """
    # Predikce používá estimator_, parametr estimator nemusí odpovídat fitu.
    frozen = getattr(model, "estimator_", None)
    pipeline = frozen.estimator if isinstance(frozen, FrozenEstimator) else None
    steps = pipeline.steps if isinstance(pipeline, Pipeline) else []
    if not isinstance(model, FixedThresholdClassifier) or [
        (name, type(step)) for name, step in steps
    ] != [("tfidf", TfidfVectorizer), ("svm", LinearSVC)]:
        msg = f"Soubor modelu {path} nemá tvar {ESTIMATOR}."
        raise InvalidInputError(msg)


# Volby TF-IDF zůstávají keyword-only, aby stávající volání zachovala výchozí chování.


# Seznam platí při načtení, ne při uložení: skops model uloží vždy a při načtení
# pustí funkci jen z tohoto seznamu. Přejmenování funkce proto rozbije načítání
# dříve uložených modelů. Oba slovníky nese functools.partial, který musí být
# v seznamu také; funkci uvnitř partialu skops kontroluje zvlášť.


@dataclass(frozen=True)
class LinearSvmTrainer:
    """Trénink TF-IDF s lineárním SVM."""

    parameters: Mapping[str, ParamValue]
    seed: Seed
    normalization: TextNormalization | None
    threshold_folds: int

    def fit(
        self,
        texts: Sequence[str],
        labels: Sequence[bool],
        subjects: Sequence[SubjectId],
    ) -> TrainedSvm:
        """Zvolí práh ve vnitřní CV a refitne pipeline na celém tréninku.

        Returns:
            Klasifikátor s uložitelným prahem a konvergencí všech fitů.

        Raises:
            InvalidInputError: Neplatné parametry SVM nebo nepoužitelný trénovací slovník.
        """
        try:
            params = SvmParameters.model_validate(self.parameters)
            vectorizer = svm_vectorizer(params, self.normalization)
            ensure_tokens(vectorizer, texts)
            tuned = TunedThresholdClassifierCV(
                Pipeline([
                    ("tfidf", vectorizer),
                    ("svm", svm_estimator(params, self.seed)),
                ]),
                scoring="f1",
                cv=threshold_splits(labels, subjects, self.threshold_folds, self.seed),
            )
            converged = fit_converged(lambda: tuned.fit(list(texts), list(labels)))
        except ValueError as error:
            msg = f"Parametry nebo trénovací slovník SVM nejsou platné: {error}"
            raise InvalidInputError(msg) from error
        # TTCV už refitoval celou pipeline; FrozenEstimator zabrání druhému fitu.
        model = FixedThresholdClassifier(
            FrozenEstimator(tuned.estimator_),
            threshold=float(tuned.best_threshold_),
            response_method="decision_function",
        ).fit(list(texts), list(labels))
        return TrainedSvm(model, converged)


@dataclass(frozen=True)
class SkopsModelFile:
    """Model uložený ve formátu skops, který se načítá bez důvěry v cizí typy a funkce."""

    path: Path

    def save(self, classifier: SklearnClassifier) -> None:
        """Uloží model s prahem a nadřazený adresář založí.

        Bajty souboru se mezi běhy mohou lišit: skops pojmenovává členy ZIPu
        podle id() objektů a ukládá čas zápisu. Stejný model proto dokládají
        stejné predikce včetně skóre, nikoli SHA-256 souboru.
        """
        self.path.parent.mkdir(parents=True, exist_ok=True)
        sio.dump(classifier.model, self.path)

    def load(self) -> SklearnClassifier:
        """Načte model; z cizích typů důvěřuje jen funkcím ze ``TRUSTED_FUNCTIONS``.

        Returns:
            Klasifikátor s načteným modelem a prahem.

        Raises:
            InvalidInputError: Soubor modelu neexistuje, je poškozený nebo
                obsahuje typ mimo důvěryhodné nebo nemá podporovaný tvar.
        """
        try:
            model = sio.load(self.path, trusted=list(TRUSTED_FUNCTIONS))
        except FileNotFoundError as error:
            msg = f"Soubor modelu {self.path} neexistuje."
            raise InvalidInputError(msg) from error
        except (zipfile.BadZipFile, UntrustedTypesFoundException) as error:
            msg = f"Soubor modelu {self.path} nelze bezpečně načíst: {error}"
            raise InvalidInputError(msg) from error
        _require_svm_shape(model, self.path)
        return SklearnClassifier(model)


@dataclass(frozen=True)
class LinearSvmTrainers:
    """Továrna lineárního SVM podle konfigurace tréninku."""

    @property
    def estimator(self) -> str:
        """Vrátí jméno algoritmu pro manifest.

        Returns:
            Jméno estimátoru.
        """
        return ESTIMATOR

    @staticmethod
    def create(
        config: TrainingConfig, normalization: TextNormalization | None
    ) -> LinearSvmTrainer:
        """Složí trenéra z parametrů a normalizace.

        Returns:
            Nenatrénovaný adaptér klasifikátoru.
        """
        return LinearSvmTrainer(
            config.parameters,
            config.seed,
            normalization=normalization,
            threshold_folds=config.threshold_folds,
        )
