"""Rozdělení bezstavové lemmatizace na souvislé díly."""

from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from mediparse.domain.digest import Sha256
from mediparse.domain.environment import Environment
from mediparse.domain.language import Language


class Shard(BaseModel):
    """Pořadové číslo dílu v úplném rozkladu tabulky."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    index: Annotated[int, Field(ge=1)]
    count: Annotated[int, Field(ge=1)]

    @model_validator(mode="after")
    def _index_within_count(self) -> Self:
        if self.index > self.count:
            msg = "Index dílu nesmí překročit počet dílů."
            raise ValueError(msg)
        return self

    def rows(self, total: int) -> range:
        """Vrátí souvislý úsek řádků příslušný tomuto dílu.

        Returns:
            Indexy řádků ve vstupní tabulce.
        """
        return range(
            (self.index - 1) * total // self.count, self.index * total // self.count
        )


class LemmatizationManifest(BaseModel):
    """Původ a otisky bezstavově lemmatizované kohorty."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    language: Language
    source_sha256: Sha256
    corpus_sha256: Sha256
    tagger: Annotated[str, Field(min_length=1)]
    tagger_sha256: Sha256
    lowercase: bool
    tag_negation: bool
    notes: Annotated[int, Field(ge=1)]
    shards: Annotated[int, Field(ge=1)]
    environment: Environment
