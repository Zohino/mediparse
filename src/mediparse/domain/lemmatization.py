"""Rozdělení bezstavové lemmatizace na souvislé díly."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from mediparse.domain.digest import Sha256
from mediparse.domain.environment import Environment
from mediparse.domain.language import Language


class LemmatizationManifest(BaseModel):
    """Původ a otisky bezstavově lemmatizované kohorty."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    language: Language
    source_sha256: Sha256
    corpus_sha256: Sha256
    model: Annotated[str, Field(min_length=1)]
    model_revision: Annotated[str, Field(min_length=1)]
    notes: Annotated[int, Field(ge=1)]
    shards: Annotated[int, Field(ge=1)]
    environment: Environment
