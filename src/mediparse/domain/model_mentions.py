"""Nálezy předtrénovaných modelů a jejich původ bez vazby na slovník."""

from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING, Literal, NamedTuple, Self

from pydantic import BaseModel, ConfigDict, model_validator

from mediparse.domain.digest import CommitSha, Sha256
from mediparse.domain.environment import Environment

if TYPE_CHECKING:
    from mediparse.domain.mention_span import MentionSpan


class MentionType(StrEnum):
    """Tři typy anotací i2b2 2010."""

    PROBLEM = "problem"
    TEST = "test"
    TREATMENT = "treatment"


class ModelMention(NamedTuple):
    """Úsek modelu s původním typem anotace."""

    span: MentionSpan
    mention_type: MentionType


class NoteMentions(NamedTuple):
    """Nálezy jedné zprávy včetně prázdného výsledku."""

    note_id: str
    mentions: tuple[ModelMention, ...]


class NerModel(BaseModel):
    """Připnutý model a volitelný balíček Stanzy."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    library: Literal["stanza", "transformers"]
    model: str
    revision: CommitSha
    package: str | None = None

    @model_validator(mode="after")
    def _package_matches_library(self) -> Self:
        if (self.library == "stanza" and not self.package) or (
            self.library == "transformers" and self.package is not None
        ):
            msg = "Balíček musí být neprázdný právě pro knihovnu stanza."
            raise ValueError(msg)
        return self


class NerConfig(BaseModel):
    """Společný dělič vět a modely označování."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    sentences: NerModel
    models: dict[str, NerModel]

    @model_validator(mode="after")
    def _same_stanza_snapshot(self) -> Self:
        if self.sentences.library != "stanza":
            msg = "Dělič vět musí používat knihovnu stanza."
            raise ValueError(msg)
        for model in self.models.values():
            if model.library == "stanza" and (
                model.model != self.sentences.model
                or model.revision != self.sentences.revision
            ):
                msg = "Stanza a dělič vět musí používat stejný model a revizi."
                raise ValueError(msg)
        return self


class MentionManifest(BaseModel):
    """Otisky nálezů a kohorty, modely a agregované počty."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    mentions_sha256: Sha256
    cohort_sha256: Sha256
    config_sha256: Sha256
    model: NerModel
    sentences: NerModel
    environment: Environment
    notes: int
    shards: int
    counts: dict[MentionType, int]
