"""Přiřazení frází a zkratek k entitám extrakce."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING

from mediparse.domain.extraction_entity import entity_names, normalized_name
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.term_spelling import canonical_spelling

if TYPE_CHECKING:
    from collections.abc import Mapping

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
                msg = f"Fráze {term!r} entit {entity_names(entities)} nemá normalizovaný tvar s okraji slov."
                raise InvalidInputError(msg)
        for term, entities in self.acronyms.items():
            if term == term.lower() or not re.fullmatch(
                r"[A-Za-z0-9](?:\S*[A-Za-z0-9])?", term
            ):
                msg = (
                    f"Zkratka {term!r} entit {entity_names(entities)} nemá platný tvar."
                )
                raise InvalidInputError(msg)
        owners: dict[str, set[Entity]] = defaultdict(set)
        for terms in (self.phrases, self.acronyms):
            for term, entities in terms.items():
                term_owners = owners[canonical_spelling(term)]
                term_owners.update(entities)
                if len(term_owners) != len({
                    entity.entity_class.reference for entity in term_owners
                }):
                    msg = f"Výraz {term!r} patří více entitám téže referenční tabulky: {entity_names(term_owners)}."
                    raise InvalidInputError(msg)

    @cached_property
    def _canonical_phrases(self) -> dict[str, frozenset[Entity]]:
        owners: dict[str, set[Entity]] = defaultdict(set)
        for term, entities in self.phrases.items():
            owners[canonical_spelling(term)].update(entities)
        return {term: frozenset(entities) for term, entities in owners.items()}

    def entities_of(self, mention: str) -> frozenset[Entity]:
        """Přiřadí frázi s variantami mezer, spojovníků a apostrofů či přesnou zkratku.

        Returns:
            Všechny entity odpovídající výrazu.
        """
        return self._canonical_phrases.get(
            canonical_spelling(mention), frozenset()
        ) | self.acronyms.get(mention, frozenset())

    def term_of(self, mention: str) -> str:
        """Vrátí pouze známý slovníkový výraz ve sjednoceném pravopisu.

        Returns:
            Kanonická fráze nebo přesná zkratka.

        Raises:
            InvalidInputError: Výraz není ve slovníku.
        """
        phrase = canonical_spelling(mention)
        if phrase in self._canonical_phrases:
            return phrase
        if mention in self.acronyms:
            return mention
        msg = "Výraz není ve slovníku."
        raise InvalidInputError(msg)

    @property
    def entities(self) -> frozenset[Entity]:
        """Vrátí všechny entity slovníku.

        Returns:
            Kandidáti dostupní alespoň jedním výrazem.
        """
        return frozenset().union(*self.phrases.values(), *self.acronyms.values())
