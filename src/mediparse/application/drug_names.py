"""Převod surových názvů předpisů stejnými pravidly jako reference."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from mediparse.domain.extraction_entity import Entity
    from mediparse.domain.extraction_reference import ReferenceRules

logger = logging.getLogger(__name__)


class DrugNameSource(Protocol):
    """Zdroj surových názvů předpisů."""

    def drug_names(self) -> Iterable[str | None]:
        """Přečte názvy předpisů včetně NULL."""


class DrugNameSink(Protocol):
    """Výstup přiřazených názvů předpisů."""

    def write(self, entities: Mapping[str, Entity]) -> None:
        """Zapíše převod názvu na entitu."""


@dataclass(frozen=True)
class DrugNameMapping:
    """Přiřazení účinných látek bez zveřejnění surových názvů."""

    rules: ReferenceRules
    source: DrugNameSource
    sink: DrugNameSink

    def run(self) -> None:
        """Převede odlišné názvy a zaloguje jen jejich počty."""
        names = {name for name in self.source.drug_names() if name is not None}
        entities = {}
        for name in names:
            if assigned := self.rules.drug_entities(name):
                entities[name] = next(iter(assigned))
        self.sink.write(entities)
        logger.info("Názvy předpisů: %d; s entitou: %d.", len(names), len(entities))
