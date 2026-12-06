"""Továrna rodin klasifikátorů a skóre pozitivní třídy."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Final, Protocol, assert_never, cast

from lightgbm import LGBMClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.representation import ClassifierFamily
from mediparse.infrastructure.complement_nb import ComplementNbLogOdds
from mediparse.infrastructure.fasttext_classifier import FastTextClassifier
from mediparse.infrastructure.nb_svm import NbSvmClassifier

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

    import numpy as np
    from sklearn.base import BaseEstimator

    from mediparse.domain.seed import Seed
    from mediparse.domain.tuning import ParamValue


# Pevný počet vláken zachovává výsledky mezi stroji i počty procesů.
LIGHTGBM_THREADS: Final = 4


# Samostatný návrat každé rodiny drží přímé mapování bez pomocné továrny.
def classifier_estimator(  # ruff: ignore[too-many-return-statements]
    family: ClassifierFamily, seed: Seed, scratch: Path
) -> BaseEstimator:
    """Vytvoří estimator rodiny; LSA provádí scorer stupně.

    Returns:
        Nenatrénovaný estimator s výchozími hyperparametry rodiny.

    Raises:
        ValueError: Transformer vyžaduje encoder větve ve scoreru.
    """
    match family:
        case ClassifierFamily.COMPLEMENT_NB:
            return ComplementNbLogOdds()
        case ClassifierFamily.LOGREG:
            return LogisticRegression()
        case ClassifierFamily.LINEAR_SVM:
            return LinearSVC(random_state=seed)
        case ClassifierFamily.NB_SVM:
            return NbSvmClassifier(random_state=seed)
        case ClassifierFamily.LIGHTGBM | ClassifierFamily.LIGHTGBM_LSA:
            # LightGBM doporučuje force_row_wise pro stabilitu mezi počty vláken.
            return LGBMClassifier(
                random_state=seed,
                deterministic=True,
                n_jobs=LIGHTGBM_THREADS,
                force_row_wise=True,
                verbose=-1,
            )
        case ClassifierFamily.FASTTEXT:
            return FastTextClassifier(scratch, random_state=seed)
        case ClassifierFamily.MULTIRESCNN:
            from mediparse.infrastructure.multirescnn import MultiResCnnClassifier

            return MultiResCnnClassifier(random_state=seed)
        case ClassifierFamily.TRANSFORMER:
            msg = "Rodinu transformer skládá scorer stupně s encoderem větve."
            raise ValueError(msg)
        case _:
            assert_never(family)


def positive_scores(model: BaseEstimator, matrix: object) -> np.ndarray:
    """Vybere skóre pozitivní třídy na škále odezvy modelu.

    Returns:
        Pravděpodobnosti, má-li je model, jinak rozhodovací skóre.
    """
    if callable(predict_proba := getattr(model, "predict_proba", None)):
        return predict_proba(matrix)[:, 1]
    return cast("_DecisionModel", model).decision_function(matrix)


class _DecisionModel(Protocol):
    def decision_function(self, matrix: object) -> np.ndarray: ...


def family_estimator(
    family: ClassifierFamily,
    params: Mapping[str, ParamValue],
    seed: Seed,
    scratch: Path,
) -> BaseEstimator:
    """Složí rodinu s pevnými parametry a společným rozpočtem řešiče.

    Returns:
        Nenatrénovaný estimator.
    """
    model = classifier_estimator(family, seed, scratch).set_params(**params)
    if family is ClassifierFamily.LOGREG:
        # Rozpočet řešiče není hyperparametr a nesmí znevýhodnit rodinu.
        model.set_params(max_iter=1000)
    return model


def fit_family(model: BaseEstimator, features: object, labels: Sequence[bool]) -> bool:
    """Naučí rodinu se společným počtem vláken BLAS.

    Returns:
        Zda fit konvergoval.
    """
    # Jedno vlákno BLAS zrychlí malé fity a odstraní vliv počtu procesů na skóre.
    with threadpool_limits(limits=1, user_api="blas"):
        return fit_converged(
            lambda: cast("_TrainableModel", model).fit(features, labels)
        )


class _TrainableModel(Protocol):
    def fit(self, features: object, labels: Sequence[bool]) -> object: ...


def diagnosis_columns(scores: np.ndarray) -> dict[Diagnosis, tuple[float, ...]]:
    """Převede sloupce multi-label skóre na doménovou pětici.

    Returns:
        Skóre diagnóz v pořadí zpráv.
    """
    columns = {}
    for j, d in enumerate(Diagnosis):
        columns[d] = tuple(float(v) for v in scores[:, j])
    return columns


def fit_converged(fit: Callable[[], object]) -> bool:
    """Fitne estimator a zachová ostatní varování jako diagnostiku volajícího.

    Returns:
        Zda všechny fity estimatoru konvergovaly.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        fit()
    # record=True zachytí i jiné kategorie; jejich diagnostika nesmí zmizet.
    for item in caught:
        if not issubclass(item.category, ConvergenceWarning):
            warnings.warn_explicit(
                item.message, item.category, item.filename, item.lineno
            )
    return not any(issubclass(item.category, ConvergenceWarning) for item in caught)
