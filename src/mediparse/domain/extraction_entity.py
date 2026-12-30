"""Identita extrahované entity a normalizace názvů."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Final, NamedTuple

from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.extraction_scope import EntityClass

if TYPE_CHECKING:
    from collections.abc import Iterable

    from mediparse.domain.extraction_scope import EntitySelection

# RE2 slučuje uvnitř jen tyto znaky; split by sloučil i nedělitelné mezery.
BLANKS: Final = r"[\t\n\f\r ]+"


class Entity(NamedTuple):
    """Klíč entity v její třídě."""

    entity_class: EntityClass
    key: str

    @property
    def classified(self) -> bool:
        """Vrátí, zda entita patří do pětice diagnóz klasifikace."""
        return self.entity_class is EntityClass.DIAGNOSES and self.key in Diagnosis


def normalized_name(name: str) -> str:
    """Normalizuje název léku i frázi stejně jako slučování názvů v R.

    Returns:
        Název s malými písmeny a sjednocenými mezerami.
    """
    return re.sub(BLANKS, " ", name).strip().lower()


def entity_names(entities: Iterable[Entity]) -> str:
    """Pojmenuje entity jednoznačně včetně třídy.

    Returns:
        Seřazené dvojice třída/klíč oddělené čárkou.
    """
    return ", ".join(
        sorted(f"{entity.entity_class}/{entity.key}" for entity in entities)
    )


def selected_entities(selection: EntitySelection) -> frozenset[Entity]:
    """Vrátí vybrané entity všech tříd včetně poolu diagnóz.

    Returns:
        Množina identit vybraných entit.
    """
    return frozenset(
        Entity(cls, key) for cls, keys in selection.entities.items() for key in keys
    ) | frozenset(
        Entity(EntityClass.DIAGNOSES, key)
        for key in (*selection.pool.by_threshold, *selection.pool.exceptions)
    )
