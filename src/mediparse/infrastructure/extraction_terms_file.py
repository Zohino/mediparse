"""Částečný model sdíleného slovníku pro strukturovanou referenci."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict

from mediparse.domain.extraction_scope import EntityClass
from mediparse.domain.icd import EntityPrefixes
from mediparse.infrastructure.diagnosis_candidates_file import Prefixes
from mediparse.infrastructure.input_file import parse_config_file

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path


class _Drug(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="ignore")
    names: tuple[str, ...]


class _Terms(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="ignore")

    diagnoses: dict[str, dict]
    symptoms: dict[str, dict]
    procedures: dict[str, dict]
    health_factors: dict[str, Prefixes]
    drugs: dict[str, _Drug]


@dataclass(frozen=True)
class ReferenceTerms:
    """Klíče kandidátů, validované předpony faktorů a názvy léků."""

    keys: Mapping[EntityClass, frozenset[str]]
    factors: EntityPrefixes
    drugs: Mapping[str, _Drug]


def load_reference_terms(path: Path) -> ReferenceTerms:
    """Načte jen pole potřebná pro referenci.

    Returns:
        Kandidáti a pravidla strukturovaných zdrojů.
    """
    return parse_config_file(path, _parse)


def _parse(text: str) -> ReferenceTerms:
    terms = _Terms.model_validate_json(text)
    return ReferenceTerms(
        keys={cls: frozenset(getattr(terms, cls.value)) for cls in EntityClass},
        factors=EntityPrefixes(
            prefixes={
                key: prefixes.by_version
                for key, prefixes in terms.health_factors.items()
            }
        ),
        drugs=terms.drugs,
    )
