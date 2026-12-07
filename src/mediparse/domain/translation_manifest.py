"""Manifesty překladu: z čeho a čím vznikl pilot a český korpus."""

from pydantic import BaseModel, ConfigDict

from mediparse.domain.digest import CommitSha, Sha256
from mediparse.domain.environment import Environment
from mediparse.domain.translation_corpus import TranslationCorpusSummary
from mediparse.domain.translation_plan import PlanHeader
from mediparse.domain.translation_run import TranslationRunLine


class TranslationPilotManifest(BaseModel):
    """Původ měření překladu a otisk veřejné tabulky pilotu."""

    model_config = ConfigDict(
        frozen=True, strict=True, extra="forbid", allow_inf_nan=False
    )

    requests_sha256: tuple[Sha256, ...]
    outputs_sha256: tuple[Sha256, ...]
    model: str
    revision: CommitSha
    translation_runs: tuple[TranslationRunLine, ...]
    results_sha256: Sha256
    defects_sha256: Sha256
    environment: Environment


class TranslationCorpusManifest(BaseModel):
    """Veřejný původ ověřeného českého korpusu a agregáty překladu."""

    model_config = ConfigDict(
        frozen=True, strict=True, extra="forbid", allow_inf_nan=False
    )

    setup: PlanHeader
    requests_sha256: Sha256
    outputs_sha256: Sha256
    source_sha256: Sha256
    corpus_sha256: Sha256
    translation_runs: tuple[TranslationRunLine, ...]
    summary: TranslationCorpusSummary
    environment: Environment
