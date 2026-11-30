"""Porty ladění a doladění stupně."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from mediparse.application.ports.experiment import (
        Clock,
        HardwareObserver,
        ModelCorpora,
        PatientPartitioner,
        TextNormalizations,
    )
    from mediparse.domain.clinical_text import TextNormalization
    from mediparse.domain.digest import Loaded
    from mediparse.domain.environment import Environment
    from mediparse.domain.split import Holdout
    from mediparse.domain.stage_refinement import RefinementInputs
    from mediparse.domain.stage_tuning import (
        SearchDescription,
        StageFoldResult,
        StageOutputs,
        StageTrialRecord,
        StageTuningConfig,
    )
    from mediparse.domain.tuning import ParamValue, Trial, ValidationScores


class StageSearch(Protocol):
    """Návrhy větví s výchozími body a obnovou historie."""

    def ask(self) -> Trial:
        """Navrhne parametry nového pokusu."""

    def complete(self, trial: Trial, value: float) -> None:
        """Uzavře pokus s cílovou hodnotou."""

    def enqueue(self, params: Mapping[str, ParamValue]) -> None:
        """Vloží parametry následujícího pokusu."""

    def restore(self, trials: Sequence[tuple[Trial, float]]) -> None:
        """Obnoví dokončené pokusy v pořadí čísel."""


class StageProgress(Protocol):
    """Trvalé pokusy a jejich validační predikce."""

    def completed(self) -> tuple[StageTrialRecord, ...]:
        """Ověří klíč a vrátí dokončené pokusy."""

    def write(
        self, record: StageTrialRecord, results: Sequence[StageFoldResult]
    ) -> None:
        """Zapíše jeden pokus se všemi foldy a diagnózami."""

    def finish(self) -> None:
        """Složí výstupy a uklidí checkpoint."""


class TrialScorer(Protocol):
    """Skóre validačních zpráv jednoho pokusu."""

    def score_folds(
        self, params: Mapping[str, ParamValue], folds: Sequence[Holdout]
    ) -> tuple[ValidationScores, ...]:
        """Fitne modely a vrátí skóre všech foldů v pořadí vstupu."""


class StageSearches(Protocol):
    """Továrna studií vznikajících po kontrole kandidátů."""

    def create(self, config: StageTuningConfig) -> StageSearch:
        """Vytvoří prázdnou studii zadané větve."""


class DescribedStageSearches(StageSearches, Protocol):
    """Továrna studií s popisem algoritmů pro manifest."""

    def describe(self, config: StageTuningConfig) -> SearchDescription:
        """Popíše sampler a pruner studie."""


class StageEnvironments(Protocol):
    """Příprava prostředí výpočtu stupně."""

    def prepare(self, config: StageTuningConfig) -> Environment:
        """Ověří zařízení a zjistí balíčky i revizi zdrojů."""


class StageOutputProgress(StageProgress, Protocol):
    """Checkpoint s otisky dokončených výstupů."""

    def outputs(self) -> StageOutputs:
        """Vrátí otisky po dokončení checkpointu."""


class StageWorkspace(Protocol):
    """Pracovní adaptéry jednoho běhu stupně."""

    @property
    def jobs(self) -> int:
        """Vrátí provozní paralelitu."""

    def scorer(
        self,
        config: StageTuningConfig,
        environment: Environment,
        normalizations: Mapping[str, TextNormalization | None],
    ) -> TrialScorer:
        """Složí výpočet skóre."""

    def progress(
        self, dataset_sha256: str, environment: Environment
    ) -> StageOutputProgress:
        """Složí checkpoint svázaný se vstupy a prostředím."""


class StageTuningInputs(Protocol):
    """Vstup konfigurace ladění s provenancí."""

    def read(self) -> Loaded[StageTuningConfig]:
        """Načte konfiguraci a její otisk."""


class StageRefinementInputs(Protocol):
    """Zdroj všech vstupů doladění."""

    def read(self) -> RefinementInputs:
        """Načte konfigurace a předkolo s provenancí."""


@dataclass(frozen=True)
class StageServices:
    """Sdílené služby orchestrace stupně."""

    corpora: ModelCorpora
    normalizations: TextNormalizations
    environments: StageEnvironments
    hardware: HardwareObserver
    workspace: StageWorkspace
    searches: DescribedStageSearches
    partitioner: PatientPartitioner
    clock: Clock
