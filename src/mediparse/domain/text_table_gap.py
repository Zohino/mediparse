"""Nesoulad dvojic zprávy a entity mezi textem a strukturovanou referencí."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict

from mediparse.domain.assertion import AssertionStatus
from mediparse.domain.digest import Sha256
from mediparse.domain.environment import Environment
from mediparse.domain.extraction_entity import Entity
from mediparse.domain.extraction_scope import EntityClass
from mediparse.domain.note_slots import COUNTED_STATUSES

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping

    from mediparse.domain.extraction_reference import ReferenceManifest
    from mediparse.domain.extraction_scope import ExtractionCategories
    from mediparse.domain.note_slots import SlotManifest


class TextCounts(BaseModel):
    """Počet dvojic z textu a jejich průnik s referencí."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    text: int
    both: int


class EntityGap(BaseModel):
    """Počty entity v tabulce, celé zprávě a jednotlivých kategoriích."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    table: int
    whole_note: TextCounts
    categories: dict[str, dict[AssertionStatus, TextCounts]]


class SourceGap(BaseModel):
    """Dva směry nesouladu s vlastními jmenovateli."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    text: int
    table: int | None
    both: int
    text_only_share: float | None
    table_only_share: float | None


class GapScope(StrEnum):
    """Rozsah entit souhrnu."""

    CANDIDATES = "candidates"
    SELECTED = "selected"


class GapSummary(BaseModel):
    """Souhrn kategorií a deduplikovaných celých zpráv podle tříd."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    categories: dict[str, SourceGap]
    whole_note: dict[EntityClass, SourceGap]


@dataclass(frozen=True)
class SharedCounts:
    """Agregované průniky kategorií a počty přes celé zprávy."""

    by_category: Mapping[tuple[str, Entity, AssertionStatus], int]
    whole_note: Mapping[Entity, TextCounts]


class TextTableGapManifest(BaseModel):
    """Veřejné počty nesouladu se společným původem vstupů."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    slots_sha256: Sha256
    reference_sha256: Sha256
    cohort_sha256: Sha256
    configs_sha256: dict[str, Sha256]
    environment: Environment
    notes: int
    summary: dict[GapScope, GapSummary]
    entities: dict[EntityClass, dict[str, EntityGap]]


def entity_gaps(
    *,
    slots: SlotManifest,
    reference: ReferenceManifest,
    categories: ExtractionCategories,
    shared: SharedCounts,
) -> dict[EntityClass, dict[str, EntityGap]]:
    """Spojí úplné manifestové počty s průniky tabulek.

    Returns:
        Všichni kandidáti včetně nul, rozdělení podle tříd.
    """
    result = {}
    for cls, counts in reference.counts.items():
        result[cls] = {}
        for key, table in counts.items():
            entity = Entity(cls, key)
            result[cls][key] = EntityGap(
                table=table,
                whole_note=shared.whole_note.get(entity, TextCounts(text=0, both=0)),
                categories={
                    name: _status_counts(entity, name, slots, shared)
                    for name, category in categories.categories.items()
                    if category.entity_class == cls
                },
            )
    return result


def _status_counts(
    entity: Entity, category: str, slots: SlotManifest, shared: SharedCounts
) -> dict[AssertionStatus, TextCounts]:
    return {
        status: TextCounts(
            text=slots.counts[category][entity.key][status],
            both=shared.by_category.get((category, entity, status), 0),
        )
        for status in COUNTED_STATUSES
    }


def _source_gap(text: int, table: int | None, both: int) -> SourceGap:
    return SourceGap(
        text=text,
        table=table,
        both=both,
        text_only_share=1 - both / text if text else None,
        table_only_share=1 - both / table if table else None,
    )


def summarize_gaps(
    entities: Mapping[EntityClass, Mapping[str, EntityGap]],
    categories: ExtractionCategories,
    scope: Collection[Entity],
) -> GapSummary:
    """Sečte dvojice; kategorie bez reference berou vždy celý slovník.

    Celá zpráva nese nový údaj jen u léků; jinde se rovná jediné kategorii třídy.

    Returns:
        Nesoulad kategorií a celých zpráv s podíly bez zaokrouhlení.
    """
    selected = {}
    for cls, counts in entities.items():
        selected[cls] = [
            gap for key, gap in counts.items() if Entity(cls, key) in scope
        ]
    by_category = {}
    for name, category in categories.categories.items():
        gaps = (
            selected[category.entity_class]
            if category.reference is not None
            else list(entities[category.entity_class].values())
        )
        counts = [count for gap in gaps for count in gap.categories[name].values()]
        by_category[name] = _source_gap(
            sum(count.text for count in counts),
            sum(gap.table for gap in gaps) if category.reference is not None else None,
            sum(count.both for count in counts),
        )
    return GapSummary(
        categories=by_category,
        whole_note={
            cls: _source_gap(
                sum(gap.whole_note.text for gap in selected[cls]),
                sum(gap.table for gap in selected[cls]),
                sum(gap.whole_note.both for gap in selected[cls]),
            )
            for cls in EntityClass
        },
    )
