"""Identita extrahované entity a normalizace názvů."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from mediparse.domain.extraction_scope import EntityClass


class Entity(NamedTuple):
    """Klíč entity v její třídě."""

    entity_class: EntityClass
    key: str


def normalized_name(name: str) -> str:
    """Normalizuje název léku i frázi stejně jako slučování názvů v R.

    Returns:
        Název s malými písmeny a sjednocenými mezerami.
    """
    # RE2 slučuje uvnitř jen tyto znaky; split by sloučil i nedělitelné mezery.
    return re.sub(r"[\t\n\f\r ]+", " ", name).strip().lower()
