"""Paměťové porty orchestrace stupně bez závislosti na encoderu a hardwaru."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import Mock

from mediparse.application.ports.experiment import ModelCorpus
from mediparse.application.ports.stage import StageServices
from mediparse.domain.clinical_text import TextNormalization
from mediparse.domain.model_input import TextPreprocessing
from mediparse.domain.stage_tuning import SearchDescription, StageOutputs
from mediparse.infrastructure.sklearn_split import StratifiedGroupFolds
from tests.hf_encoder_support import SPEC
from tests.manifest_support import training_manifest
from tests.screening_support import SHARED, notes
from tests.stage_support import (
    CapturingScorer,
    FixedSearch,
    MemoryProgress,
    StepClock,
    stage_config,
)

if TYPE_CHECKING:
    from mediparse.domain.run_manifest import (
        DiagnosticStrip,
        StageRefinementManifest,
        StageTuningManifest,
    )
    from mediparse.domain.stage_tuning import StageTuningConfig

ENVIRONMENT = training_manifest().environment
HARDWARE = training_manifest().hardware
NORMALIZATION = TextNormalization(acronyms={"SYN": "synthetic"}, variants={})
NORMALIZATIONS = {"test": None, "r1": NORMALIZATION}


class OutputProgress(MemoryProgress):
    """Paměťový checkpoint s pevnými otisky hotových výstupů."""

    @staticmethod
    def outputs() -> StageOutputs:
        """Vrátí otisky nezávislé na skutečném souborovém systému.

        Returns:
            Pevné, navzájem různé otisky výsledků a predikcí.
        """
        return StageOutputs("d" * 64, "e" * 64)


def encoder_stage_config() -> StageTuningConfig:
    """Sestaví encoder a slovníkovou reprezentaci pro kontrolu mapy normalizací.

    Returns:
        Čtyři větve a jeden náhodný pokus.
    """
    return stage_config(
        representations=[
            SPEC.model_dump(mode="json"),
            stage_config().model_dump(mode="json")["representations"][0],
        ],
        trials=5,
    )


def run_services(*, strip: DiagnosticStrip | None = None) -> tuple[StageServices, Mock]:
    """Složí paměťový korpus, scorer, checkpoint a zachytávající pracovní port.

    Returns:
        Služby use casu a mock workspace pro kontrolu předaných hodnot.
    """
    corpus = ModelCorpus(
        table=Mock(
            subjects=Mock(return_value=frozenset(n.subject_id for n in notes())),
            read_patients=Mock(
                side_effect=lambda subjects: tuple(
                    n for n in notes() if n.subject_id in subjects
                )
            ),
        ),
        strip=strip,
        split=Mock(read=Mock(return_value=SHARED)),
        dataset_sha256="a" * 64,
        lemmas_sha256=None,
    )
    workspace = Mock(
        jobs=2,
        scorer=Mock(return_value=CapturingScorer()),
        progress=Mock(return_value=OutputProgress()),
    )
    services = StageServices(
        corpora=Mock(load=Mock(return_value=corpus)),
        normalizations=Mock(
            load=Mock(
                side_effect={
                    TextPreprocessing.NONE: None,
                    TextPreprocessing.DICTIONARY: NORMALIZATION,
                }.__getitem__
            )
        ),
        environments=Mock(prepare=Mock(return_value=ENVIRONMENT)),
        hardware=Mock(
            observe=Mock(return_value=nullcontext(SimpleNamespace(hardware=HARDWARE)))
        ),
        workspace=workspace,
        searches=Mock(
            create=Mock(
                return_value=FixedSearch(
                    enqueued=[(-1, encoder_stage_config().branches[0].default_params())]
                )
            ),
            describe=Mock(
                return_value=SearchDescription("synthetic sampler", "synthetic pruner")
            ),
        ),
        partitioner=StratifiedGroupFolds(),
        clock=StepClock(),
    )
    return services, workspace


def assert_run_provenance(
    manifest: StageTuningManifest | StageRefinementManifest, workspace: Mock
) -> None:
    """Ověří průchod specifikace encoderu, prostředí, normalizací a otisků."""
    assert manifest.encoders == (SPEC,)
    assert workspace.scorer.call_args.args[1] is ENVIRONMENT
    assert workspace.scorer.call_args.args[2] == NORMALIZATIONS
    assert manifest.hardware == HARDWARE
    assert manifest.results_sha256 == "d" * 64
    assert manifest.predictions_sha256 == "e" * 64
