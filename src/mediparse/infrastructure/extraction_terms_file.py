"""Striktní model sdíleného slovníku extrakce."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from mediparse.domain.extraction_scope import EntityClass
from mediparse.domain.icd import EntityPrefixes, validate_prefixes
from mediparse.infrastructure.diagnosis_candidates_file import Prefixes
from mediparse.infrastructure.input_file import parse_config_file

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from mediparse.domain.icd import IcdPrefixes

type NonemptyString = Annotated[str, Field(min_length=1)]
type Names = Annotated[tuple[NonemptyString, ...], Field(min_length=1)]
type Entries[T] = Annotated[dict[NonemptyString, T], Field(min_length=1)]


class EntityNames(BaseModel):
    """Fráze a zkratky jedné entity."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    keywords_en: Names
    acronyms_en: tuple[NonemptyString, ...]


class Symptom(EntityNames):
    """Výrazy symptomu s anglickým názvem."""

    label_en: NonemptyString


class Factor(EntityNames, Prefixes):
    """Výrazy faktoru a jeho předpony ICD."""

    # Prefixes by jinak vrátil extra="ignore" a propustil překlepy polí.
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    label_cs: NonemptyString


class Drug(EntityNames):
    """Výrazy léku a názvy ve strukturovaných předpisech."""

    names: Names


class ExtractionTerms(BaseModel):
    """Úplný slovník všech pěti tříd extrakce."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    diagnoses: Entries[EntityNames]
    symptoms: Entries[Symptom]
    procedures: Entries[EntityNames]
    health_factors: Entries[Factor]
    drugs: Entries[Drug]

    @model_validator(mode="after")
    def _valid_factor_prefixes(self) -> Self:
        validate_prefixes(self._factor_prefixes)
        return self

    @property
    def keys(self) -> dict[EntityClass, frozenset[str]]:
        """Vrátí klíče kandidátů podle tříd.

        Returns:
            Klíče všech entit slovníku.
        """
        return {cls: frozenset(self.entries(cls)) for cls in EntityClass}

    def entries(self, cls: EntityClass) -> Mapping[str, EntityNames]:
        """Vrátí záznamy požadované třídy.

        Returns:
            Výrazy entit podle klíče.
        """
        return getattr(self, cls.value)

    @property
    def factors(self) -> EntityPrefixes:
        """Vrátí předpony faktorů v doménovém tvaru.

        Returns:
            Validované přiřazení předpon faktorům.
        """
        return EntityPrefixes(prefixes=self._factor_prefixes)

    @property
    def _factor_prefixes(self) -> dict[str, IcdPrefixes]:
        return {key: factor.by_version for key, factor in self.health_factors.items()}


def load_extraction_terms(path: Path) -> ExtractionTerms:
    """Načte a striktně ověří celý slovník extrakce.

    Returns:
        Slovník kandidátů a jejich výrazů.
    """
    return parse_config_file(path, ExtractionTerms.model_validate_json)
