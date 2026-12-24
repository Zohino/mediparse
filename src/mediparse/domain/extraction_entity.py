"""Identita extrahované entity a normalizace názvů."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Final, NamedTuple

if TYPE_CHECKING:
    from collections.abc import Iterable

    from mediparse.domain.extraction_scope import EntityClass


# RE2 slučuje uvnitř jen tyto znaky; split by sloučil i nedělitelné mezery.
BLANKS: Final = r"[\t\n\f\r ]+"


class Entity(NamedTuple):
    """Klíč entity v její třídě."""

    entity_class: EntityClass
    key: str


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
