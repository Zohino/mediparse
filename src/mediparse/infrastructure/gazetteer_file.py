"""Složení gazetteeru ze sdílených configů extrakce a poolu diagnóz."""

from __future__ import annotations

from collections import defaultdict
from itertools import chain
from typing import TYPE_CHECKING, Self

from pydantic import BaseModel, ConfigDict, model_validator

from mediparse.domain.diagnosis import missing_diagnoses
from mediparse.domain.extraction_entity import Entity, normalized_name
from mediparse.domain.extraction_scope import EntityClass
from mediparse.domain.gazetteer import Gazetteer
from mediparse.infrastructure.extraction_terms_file import (
    EntityNames,
    Entries,
    NonemptyString,
    load_extraction_terms,
)
from mediparse.infrastructure.input_file import parse_config_file

if TYPE_CHECKING:
    from pathlib import Path


class _PoolNames(EntityNames):
    model_config = ConfigDict(frozen=True, strict=True, extra="ignore")

    variants_en: tuple[NonemptyString, ...] = ()


class _Pool(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="ignore")

    candidates: Entries[_PoolNames]

    @model_validator(mode="after")
    def _classification_has_variants(self) -> Self:
        missing = missing_diagnoses(
            key for key, names in self.candidates.items() if names.variants_en
        )
        if missing:
            msg = f"Diagnózám chybí variants_en: {', '.join(missing)}."
            raise ValueError(msg)
        return self


def load_gazetteer(terms: Path, candidates: Path) -> Gazetteer:
    """Načte výrazy všech kandidátů včetně variant pětice.

    Returns:
        Validovaný slovník frází a zkratek.
    """
    vocabulary = load_extraction_terms(terms)
    pool = parse_config_file(candidates, _Pool.model_validate_json)
    entries = (
        (Entity(cls, key), names)
        for cls in EntityClass
        for key, names in getattr(vocabulary, cls.value).items()
    )
    pool_entries = (
        (Entity(EntityClass.DIAGNOSES, key), names)
        for key, names in pool.candidates.items()
    )
    phrases: dict[str, set[Entity]] = defaultdict(set)
    acronyms: dict[str, set[Entity]] = defaultdict(set)
    for entity, names in chain(entries, pool_entries):
        for phrase in names.keywords_en:
            phrases[phrase].add(entity)
        for acronym in names.acronyms_en:
            acronyms[acronym].add(entity)
    for key, names in pool.candidates.items():
        for variant in names.variants_en:
            phrases[normalized_name(variant)].add(Entity(EntityClass.DIAGNOSES, key))
    return Gazetteer(
        phrases={term: frozenset(owners) for term, owners in phrases.items()},
        acronyms={term: frozenset(owners) for term, owners in acronyms.items()},
    )
