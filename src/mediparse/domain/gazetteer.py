"""Přesné přiřazení frází a zkratek k entitám extrakce."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mediparse.domain.extraction_entity import normalized_name
from mediparse.domain.inputs import InvalidInputError

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from mediparse.domain.extraction_entity import Entity


@dataclass(frozen=True, kw_only=True)
class Gazetteer:
    """Slovník výrazů s jednoznačností uvnitř referenční tabulky."""

    phrases: Mapping[str, frozenset[Entity]]
    acronyms: Mapping[str, frozenset[Entity]]

    def __post_init__(self) -> None:
        """Ověří tvar výrazů a jejich vlastníky.

        Raises:
            InvalidInputError: Výraz má vadný tvar nebo více vlastníků v tabulce.
        """
        # Hledání obaluje výrazy hranicemi slov; jiné okraje by zabránily nalezení výrazu.
        for term, entities in self.phrases.items():
            if term != normalized_name(term) or not re.fullmatch(
                r"[a-z0-9](?:.*[a-z0-9])?", term
            ):
                msg = f"Fráze {term!r} entit {_entity_names(entities)} nemá normalizovaný tvar s okraji slov."
                raise InvalidInputError(msg)
        for term, entities in self.acronyms.items():
            if term == term.lower() or not re.fullmatch(
                r"[A-Za-z0-9](?:\S*[A-Za-z0-9])?", term
            ):
                msg = f"Zkratka {term!r} entit {_entity_names(entities)} nemá platný tvar."
                raise InvalidInputError(msg)
        owners: dict[str, set[Entity]] = defaultdict(set)
        for terms in (self.phrases, self.acronyms):
            for term, entities in terms.items():
                owners[term.lower()].update(entities)
                term_owners = owners[term.lower()]
                if len(term_owners) != len({
                    entity.entity_class.reference for entity in term_owners
                }):
                    msg = f"Výraz {term!r} patří více entitám téže referenční tabulky: {_entity_names(term_owners)}."
                    raise InvalidInputError(msg)

    def entities_of(self, mention: str) -> frozenset[Entity]:
        """Přiřadí přesnou frázi bez ohledu na velikost a přesnou zkratku.

        Returns:
            Všechny entity odpovídající výrazu.
        """
        return self.phrases.get(
            normalized_name(mention), frozenset()
        ) | self.acronyms.get(mention, frozenset())

    @property
    def entities(self) -> frozenset[Entity]:
        """Vrátí všechny entity slovníku.

        Returns:
            Kandidáti dostupní alespoň jedním výrazem.
        """
        return frozenset().union(*self.phrases.values(), *self.acronyms.values())


def _entity_names(entities: Iterable[Entity]) -> str:
    return ", ".join(
        sorted(f"{entity.entity_class}/{entity.key}" for entity in entities)
    )
