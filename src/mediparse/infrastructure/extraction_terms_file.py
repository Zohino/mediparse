"""Částečný model sdíleného slovníku pro strukturovanou referenci."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, model_validator

from mediparse.domain.extraction_scope import EntityClass
from mediparse.domain.icd import EntityPrefixes, IcdVersion
from mediparse.infrastructure.diagnosis_candidates_file import _Prefixes
from mediparse.infrastructure.input_file import parse_config_file

if TYPE_CHECKING:
    from pathlib import Path


class _Drug(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="ignore")
    names: tuple[str, ...]


class ReferenceTerms(BaseModel):
    """Klíče kandidátů, předpony faktorů a názvy léků bez textových výrazů."""

    model_config = ConfigDict(frozen=True, strict=True, extra="ignore")

    diagnoses: dict[str, dict]
    symptoms: dict[str, dict]
    procedures: dict[str, dict]
    health_factors: dict[str, _Prefixes]
    drugs: dict[str, _Drug]

    @model_validator(mode="after")
    def _valid_factors(self) -> ReferenceTerms:
        _ = self.factors
        return self

    @property
    def keys(self) -> dict[EntityClass, frozenset[str]]:
        """Vrátí kandidáty všech tříd.

        Returns:
            Klíče členěné třídou.
        """
        return {cls: frozenset(getattr(self, cls.value)) for cls in EntityClass}

    @property
    def factors(self) -> EntityPrefixes:
        """Vrátí validované předpony faktorů.

        Returns:
            Předpony faktorů podle verze.
        """
        return EntityPrefixes(
            prefixes={
                key: {
                    IcdVersion.NINE: value.icd9_prefixes,
                    IcdVersion.TEN: value.icd10_prefixes,
                }
                for key, value in self.health_factors.items()
            }
        )


def load_reference_terms(path: Path) -> ReferenceTerms:
    """Načte jen pole potřebná pro referenci.

    Returns:
        Kandidáti a pravidla strukturovaných zdrojů.
    """
    return parse_config_file(path, ReferenceTerms.model_validate_json)
