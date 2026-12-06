"""Sdílené porty experimentu ML: vstup, dělení pacientů, klasifikace, predikce a metriky."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence
    from contextlib import AbstractContextManager

    from mediparse.domain.clinical_text import TextNormalization
    from mediparse.domain.costs import GpuMeasurement
    from mediparse.domain.diagnosis import Diagnosis
    from mediparse.domain.environment import Hardware
    from mediparse.domain.evaluation import BinaryMetrics, Classification, Prediction
    from mediparse.domain.identity import SubjectId
    from mediparse.domain.input_note import InputNote
    from mediparse.domain.model_input import TextPreprocessing
    from mediparse.domain.run_manifest import DiagnosticStrip
    from mediparse.domain.seed import Seed
    from mediparse.domain.split import SharedSplit
    from mediparse.domain.transformer_pilot import (
        PilotEpoch,
        PilotRecord,
        PilotRun,
        PilotTraining,
    )
    from mediparse.domain.tuning import MaxF1


class InputTable(Protocol):
    """Vstupní tabulka zpráv s labely."""

    def read(self) -> tuple[InputNote, ...]:
        """Přečte řádky v pořadí tabulky."""


class PatientNoteTable(InputTable, Protocol):
    """Tabulka s levným přehledem pacientů a výběrovým čtením zpráv."""

    def subjects(self) -> frozenset[SubjectId]:
        """Vrátí všechny pacienty tabulky bez načítání textů."""

    def read_patients(self, subjects: frozenset[SubjectId]) -> tuple[InputNote, ...]:
        """Přečte zprávy daných pacientů v pořadí tabulky."""


class SplitSource(Protocol):
    """Zdroj hotového splitu, který spočetl krok před tréninkem a evaluací."""

    def read(self) -> SharedSplit:
        """Vrátí split s jeho parametry."""


class TextClassifier(Protocol):
    """Natrénovaný klasifikátor pětice diagnóz."""

    def classify(
        self, texts: Sequence[str]
    ) -> tuple[Mapping[Diagnosis, Classification], ...]:
        """Určí label a rozhodovací skóre pro každý text."""


class PredictionSource(Protocol):
    """Zdroj predikcí testovacích zpráv."""

    def read(self) -> tuple[Prediction, ...]:
        """Přečte predikce v pořadí zdroje."""


class PredictionSink(Protocol):
    """Výstup predikcí testovacích zpráv."""

    def write(self, predictions: Sequence[Prediction]) -> None:
        """Zapíše predikce."""


class PatientPartitioner(Protocol):
    """Stratifikované rozdělení pacientů do disjunktních částí."""

    def partition(
        self,
        subjects: Sequence[SubjectId],
        strata: Sequence[int],
        parts: int,
        seed: Seed,
    ) -> tuple[frozenset[SubjectId], ...]:
        """Rozdělí pacienty do daného počtu částí podle stratifikace zpráv."""


class Scorer(Protocol):
    """Výpočet metrik binární klasifikace."""

    def score(
        self, truth: Sequence[bool], predicted: Sequence[bool], scores: Sequence[float]
    ) -> BinaryMetrics:
        """Spočte metriky predikcí a skóre proti pravdě."""


class Clock(Protocol):
    """Monotonní hodiny pro měření rozdílu časů v sekundách."""

    def now(self) -> float:
        """Vrátí čas v sekundách s libovolným pevným počátkem."""


class PilotTrainer(Protocol):
    """Trénink jedné varianty bez přístupu k labelům validace."""

    def train(
        self,
        run: PilotRun,
        training: PilotTraining,
        fit: Sequence[InputNote],
        stop: Sequence[InputNote],
        validation: Sequence[str],
    ) -> Iterator[PilotEpoch]:
        """Vydá měření a skóre po každé epoše."""


class PilotSink(Protocol):
    """Veřejná tabulka agregátů dokončených běhů pilotu."""

    def write(self, records: Sequence[PilotRecord]) -> None:
        """Přepíše tabulku všemi dosavadními záznamy."""


@dataclass(frozen=True)
class ModelCorpus:
    """Složené adaptéry korpusu a jeho záznamy pro manifest."""

    table: PatientNoteTable
    strip: DiagnosticStrip | None
    split: SplitSource
    dataset_sha256: str
    lemmas_sha256: str | None


class ModelCorpora(Protocol):
    """Zdroj korpusu modelových kroků."""

    def load(self, *, strip_diagnostic_sections: bool, lemmatized: bool) -> ModelCorpus:
        """Přepínačem lemmatized vybere lemmata; strip_diagnostic_sections řídí odstranění sekcí."""


class TextNormalizations(Protocol):
    """Zdroj normalizací textu pro reprezentace."""

    def load(self, level: TextPreprocessing) -> TextNormalization | None:
        """Načte normalizaci dané úrovně."""


class HardwareObservation(Protocol):
    """Hardware a dokončené měření téhož okna."""

    @property
    def hardware(self) -> Hardware:
        """Vrátí popis pozorovaného hardwaru."""

    def measurement(self) -> GpuMeasurement:
        """Vrátí měření po zavření okna."""


class HardwareObserver(Protocol):
    """Pozorování hardwaru po dobu výpočtu."""

    def observe(self) -> AbstractContextManager[HardwareObservation]:
        """Otevře okno pozorování hardwaru."""


class ScoringModel(Protocol):
    """Naučený model rodiny se skóre pěti diagnóz."""

    @property
    def converged(self) -> bool:
        """Zda konvergovaly všechny fity."""

    @property
    def best_epoch(self) -> int | None:
        """Vybraná epocha sítě, jinak None."""

    def scores(self, texts: Sequence[str]) -> Mapping[Diagnosis, tuple[float, ...]]:
        """Vrátí skóre v pořadí textů pro každou diagnózu."""


class BranchTrainer[M: ScoringModel](Protocol):
    """Trénink rodiny s oddělenou vnitřní validací."""

    def fit(
        self,
        train: Sequence[str],
        labels: Mapping[Diagnosis, Sequence[bool]],
        validation: Sequence[str],
        validation_labels: Mapping[Diagnosis, Sequence[bool]],
    ) -> M:
        """Naučí model bez přístupu k testu foldu."""


class ModelStore[M](Protocol):
    """Úložiště naučeného modelu a validačních prahů."""

    def save(self, model: M, thresholds: Mapping[Diagnosis, MaxF1]) -> None:
        """Uloží model a prahy pěti diagnóz."""


class ModelSource(Protocol):
    """Zdroj uloženého modelu."""

    def load(self) -> TextClassifier:
        """Načte uložený klasifikátor.

        Raises:
            InvalidInputError: Model chybí, nelze ho načíst nebo nemá podporovaný tvar.
        """
