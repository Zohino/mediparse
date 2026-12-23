"""Trénink uložitelných větví evaluace se společnými kameny ladění."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Final, cast

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.representation import (
    ClassifierFamily,
    TfidfRepresentation,
    TokensSpec,
    Word2VecRepresentation,
)
from mediparse.domain.scoring_model import FittedBranch, ScorePrecision
from mediparse.infrastructure.complement_nb import ComplementNbLogOdds
from mediparse.infrastructure.nb_svm import NbSvmClassifier
from mediparse.infrastructure.sklearn_families import (
    diagnosis_columns,
    family_estimator,
    fit_family,
    positive_scores,
)
from mediparse.infrastructure.tfidf_text import (
    TfidfParameters,
    ensure_tokens,
    joined_tokens,
    require_tokens,
    tfidf_vectorizer,
)
from mediparse.infrastructure.word2vec import Word2VecFeatures
from mediparse.infrastructure.word_ngrams import WordNgramWeights

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from sklearn.base import BaseEstimator
    from sklearn.feature_extraction.text import TfidfVectorizer

    from mediparse.domain.clinical_text import TextNormalization
    from mediparse.domain.seed import Seed
    from mediparse.domain.stage_tuning import Branch, StageNetwork
    from mediparse.domain.training import TrainingConfig
    from mediparse.domain.tuning import ParamValue
    from mediparse.infrastructure.multirescnn import MultiResCnnClassifier


EVALUATION_FAMILIES: Final = {
    ClassifierFamily.COMPLEMENT_NB: ComplementNbLogOdds,
    ClassifierFamily.LOGREG: LogisticRegression,
    ClassifierFamily.LINEAR_SVM: LinearSVC,
    ClassifierFamily.NB_SVM: NbSvmClassifier,
}


def _classifier_parameters(model: BaseEstimator) -> int:
    if isinstance(model, ComplementNbLogOdds):
        return model.model_.feature_log_prob_.size
    if isinstance(model, NbSvmClassifier):
        return model.r_.size + model.coef_.size + model.intercept_.size
    linear = cast("LogisticRegression | LinearSVC", model)
    return linear.coef_.size + linear.intercept_.size


def _family_scores(
    classifiers: Mapping[Diagnosis, BaseEstimator], matrix: object
) -> dict[Diagnosis, tuple[float, ...]]:
    scores = {}
    for diagnosis, model in classifiers.items():
        scores[diagnosis] = tuple(
            float(value) for value in positive_scores(model, matrix)
        )
    return scores


@dataclass(frozen=True)
class TfidfModel:
    """Společné TF-IDF a pět binárních estimátorů."""

    precision: ClassVar[ScorePrecision] = ScorePrecision.DOUBLE

    branch: str
    vectorizer: TfidfVectorizer
    classifiers: Mapping[Diagnosis, BaseEstimator]

    @property
    def parameter_count(self) -> int:
        """Vrátí počet naučených čísel čtených při skórování.

        Returns:
            Počet parametrů bez rozhodovacích prahů.
        """
        # IDF čte vectorizer i před NB-SVM, které pak použije jen přítomnost.
        return self.vectorizer.idf_.size + sum(
            _classifier_parameters(model) for model in self.classifiers.values()
        )

    def scores(self, texts: Sequence[str]) -> Mapping[Diagnosis, tuple[float, ...]]:
        """Vrátí skóre pěti diagnóz.

        Returns:
            Skóre v pořadí textů.
        """
        return _family_scores(self.classifiers, self.vectorizer.transform(texts))


@dataclass(frozen=True)
class WordNgramModel:
    """Přítomnost slovních n-gramů s hotovými vahami pěti diagnóz."""

    precision: ClassVar[ScorePrecision] = ScorePrecision.DOUBLE

    branch: str
    ngrams: WordNgramWeights
    normalization: TextNormalization | None

    @property
    def parameter_count(self) -> int:
        """Vrátí počet vah včetně pomocných prefixů a biasů bez neznámého uzlu.

        Returns:
            Počet naučených čísel včetně pomocných uzlů chybějících prefixů.
        """
        return (len(self.ngrams.keys) - 1) * len(
            Diagnosis
        ) + self.ngrams.intercepts.size

    def scores(self, texts: Sequence[str]) -> Mapping[Diagnosis, tuple[float, ...]]:
        """Vrátí skóre z přítomnosti n-gramů po společné tokenizaci.

        Returns:
            Skóre pěti diagnóz v pořadí textů.
        """
        analyzer = tfidf_vectorizer(self.normalization).build_analyzer()
        matrix = np.array([
            self.ngrams.score(analyzer(text)) for text in texts
        ]).reshape(len(texts), len(Diagnosis))
        return diagnosis_columns(matrix)


@dataclass(frozen=True)
class Word2VecModel:
    """Průměry naučených slovních vektorů a pět estimátorů."""

    # LinearSVC počítá skalární součin ve float64; logistická regrese by float32 zachovala.
    precision: ClassVar[ScorePrecision] = ScorePrecision.DOUBLE

    branch: str
    features: Word2VecFeatures
    normalization: TextNormalization | None
    classifiers: Mapping[Diagnosis, BaseEstimator]

    @property
    def parameter_count(self) -> int:
        """Vrátí počet naučených čísel čtených při skórování.

        Returns:
            Počet parametrů bez rozhodovacích prahů.
        """
        return (
            self.features.vectors.vectors.size
            + cast("np.ndarray", self.features.scaler.mean_).size
            + cast("np.ndarray", self.features.scaler.scale_).size
            + sum(_classifier_parameters(model) for model in self.classifiers.values())
        )

    def scores(self, texts: Sequence[str]) -> Mapping[Diagnosis, tuple[float, ...]]:
        """Vrátí skóre ze standardizovaných průměrů slov.

        Returns:
            Skóre v pořadí textů.
        """
        prepare = joined_tokens(self.normalization)
        matrix = self.features.transform([prepare(text).split() for text in texts])
        return _family_scores(self.classifiers, matrix)


@dataclass(frozen=True)
class MultiResCnnModel:
    """Síť učící pět diagnóz společně."""

    precision: ClassVar[ScorePrecision] = ScorePrecision.SINGLE

    branch: str
    model: MultiResCnnClassifier
    normalization: TextNormalization | None

    @property
    def parameter_count(self) -> int:
        """Vrátí počet naučených čísel čtených při skórování.

        Returns:
            Počet parametrů bez rozhodovacích prahů.
        """
        return sum(parameter.numel() for parameter in self.model.model_.parameters())

    def scores(self, texts: Sequence[str]) -> Mapping[Diagnosis, tuple[float, ...]]:
        """Vrátí logity pěti výstupů sítě.

        Returns:
            Skóre v pořadí textů.
        """
        prepare = joined_tokens(self.normalization)
        matrix = self.model.decision_function([prepare(text) for text in texts])
        return diagnosis_columns(matrix)


type BranchModel = TfidfModel | WordNgramModel | Word2VecModel | MultiResCnnModel


@dataclass(frozen=True)
class SklearnBranchTrainer:
    """Trénink větve na fit části bez refitu na validačních pacientech."""

    branch: Branch
    parameters: Mapping[str, ParamValue]
    normalization: TextNormalization | None
    seed: Seed
    scratch: Path
    network: StageNetwork | None

    def fit(
        self,
        train: Sequence[str],
        labels: Mapping[Diagnosis, Sequence[bool]],
        validation: Sequence[str],
        validation_labels: Mapping[Diagnosis, Sequence[bool]],
    ) -> FittedBranch[BranchModel]:
        """Naučí reprezentaci i rodinu a síť převede na CPU před volbou prahů.

        Returns:
            Naučený model pro skórování nových textů.

        Raises:
            InvalidInputError: Parametry nebo trénovací slovník nejsou platné.
        """
        try:
            return self._fit(train, labels, validation, validation_labels)
        except ValueError as error:
            msg = f"Parametry nebo trénovací slovník větve nejsou platné: {error}"
            raise InvalidInputError(msg) from error

    def _fit(
        self,
        train: Sequence[str],
        labels: Mapping[Diagnosis, Sequence[bool]],
        validation: Sequence[str],
        validation_labels: Mapping[Diagnosis, Sequence[bool]],
    ) -> FittedBranch[BranchModel]:
        rep, family = self.branch.params_of(self.parameters)
        spec = self.branch.representation
        if isinstance(spec, TokensSpec):
            return self._network(train, labels, validation, validation_labels, family)
        if isinstance(spec, TfidfRepresentation):
            params = TfidfParameters.model_validate(rep)
            vectorizer = tfidf_vectorizer(
                self.normalization,
                analyzer=spec.analyzer,
                ngram_range=(params.ngram_min, params.ngram_max),
                min_df=params.min_df,
                max_df=params.max_df,
                sublinear_tf=params.sublinear_tf,
            )
            ensure_tokens(vectorizer, train)
            matrix = vectorizer.fit_transform(train)
            classifiers, converged = self._families(matrix, labels, family)
            model: BranchModel = TfidfModel(self.branch.name, vectorizer, classifiers)
            if (
                spec.analyzer == "word"
                and self.branch.family.family is ClassifierFamily.NB_SVM
            ):
                model = WordNgramModel(
                    self.branch.name,
                    WordNgramWeights.from_nb_svm(
                        vectorizer.vocabulary_,
                        params.ngram_max,
                        [cast("NbSvmClassifier", classifiers[d]) for d in Diagnosis],
                    ),
                    self.normalization,
                )
            return FittedBranch(model, converged, None)
        spec = cast("Word2VecRepresentation", spec)
        prepare = joined_tokens(self.normalization)
        documents = [prepare(text).split() for text in train]
        # Stejný počet vláken jako v ladění zrychluje fit za cenu nedeterminismu gensim.
        features = Word2VecFeatures.fit(
            {**rep, "workers": spec.workers, "seed": self.seed}, documents
        )
        classifiers, converged = self._families(
            features.transform(documents), labels, family
        )
        return FittedBranch(
            Word2VecModel(self.branch.name, features, self.normalization, classifiers),
            converged,
            None,
        )

    def _families(
        self,
        matrix: object,
        labels: Mapping[Diagnosis, Sequence[bool]],
        params: Mapping[str, ParamValue],
    ) -> tuple[dict[Diagnosis, BaseEstimator], bool]:
        classifiers = {
            d: family_estimator(
                self.branch.family.family, params, self.seed, self.scratch
            )
            for d in Diagnosis
        }
        converged = [
            fit_family(model, matrix, labels[d]) for d, model in classifiers.items()
        ]
        return classifiers, all(converged)

    def _network(
        self,
        train: Sequence[str],
        labels: Mapping[Diagnosis, Sequence[bool]],
        validation: Sequence[str],
        validation_labels: Mapping[Diagnosis, Sequence[bool]],
        params: Mapping[str, ParamValue],
    ) -> FittedBranch[BranchModel]:
        from mediparse.infrastructure.multirescnn import MultiResCnnClassifier

        prepare = joined_tokens(self.normalization)
        documents = [prepare(text) for text in train]
        require_tokens(document.split() for document in documents)
        network = cast("StageNetwork", self.network)
        model = MultiResCnnClassifier(random_state=self.seed).set_params(
            **params, **network.estimator_params(network.device)
        )
        model.fit(
            documents,
            np.array([labels[d] for d in Diagnosis]).T,
            [prepare(text) for text in validation],
            np.array([validation_labels[d] for d in Diagnosis]).T,
        )
        # Práh i test musí používat stejná CPU skóre jako následná inference.
        restored = MultiResCnnClassifier.restore(
            {k: v for k, v in model.get_params().items() if k != "device"},
            model.vocabulary_,
            model.export_state(),
            device="cpu",
        )
        return FittedBranch(
            MultiResCnnModel(self.branch.name, restored, self.normalization),
            model.converged_,
            model.best_epoch_,
        )


@dataclass(frozen=True)
class BranchTrainers:
    """Továrna trenérů evaluace podle stupně a vstupu ablace."""

    scratch: Path

    def create(
        self,
        config: TrainingConfig,
        branch: Branch,
        normalization: TextNormalization | None,
        network: StageNetwork | None,
    ) -> SklearnBranchTrainer:
        """Složí trenéra s pevnými parametry.

        Returns:
            Trenér podporované větve.

        Raises:
            InvalidInputError: Větev zatím nemá trénink evaluace.
        """
        supported = (
            isinstance(
                branch.representation, (TfidfRepresentation, Word2VecRepresentation)
            )
            and branch.family.family in EVALUATION_FAMILIES
        ) or (
            isinstance(branch.representation, TokensSpec)
            and branch.family.family is ClassifierFamily.MULTIRESCNN
            and network is not None
        )
        if not supported:
            msg = f"Větev {branch.name} zatím nemá trénink evaluace."
            raise InvalidInputError(msg)
        return SklearnBranchTrainer(
            branch, config.parameters, normalization, config.seed, self.scratch, network
        )
