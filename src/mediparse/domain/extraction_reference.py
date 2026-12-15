"""Přiřazení kandidátů extrakce ke strukturovaným kódům a názvům léků."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, NamedTuple

from pydantic import BaseModel, ConfigDict

from mediparse.domain.digest import Sha256
from mediparse.domain.environment import Environment
from mediparse.domain.extraction_scope import EntityClass, ReferenceTable
from mediparse.domain.icd import EntityPrefixes, IcdCode, IcdVersion, RawCode
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.mimic_table import TableProvenance

if TYPE_CHECKING:
    from collections.abc import Mapping


class Entity(NamedTuple):
    """Klíč entity v její třídě."""

    entity_class: EntityClass
    key: str


def normalized_drug_name(name: str) -> str:
    """Normalizuje název stejně jako slučování předpisů v R.

    Returns:
        Název s malými písmeny a sjednocenými mezerami.
    """
    # RE2 slučuje uvnitř jen tyto znaky; split by sloučil i nedělitelné mezery.
    return re.sub(r"[\t\n\f\r ]+", " ", name).strip().lower()


def symptom_group(code: IcdCode) -> str | None:
    """Určí skupinu symptomu v klasifikaci ICD-10.

    Returns:
        První tři znaky kódu kapitoly R, jinak None.
    """
    return (
        code.code[:3]
        if code.version is IcdVersion.TEN and code.code.startswith("R")
        else None
    )


@dataclass(frozen=True, kw_only=True)
class ReferenceRules:
    """Veřejné mapy a kandidáti určující reference bez závislosti na tabulkách."""

    keys: Mapping[EntityClass, frozenset[str]]
    pool: EntityPrefixes
    factors: EntityPrefixes
    diagnoses: Mapping[IcdCode, str]
    procedures: Mapping[IcdCode, str]
    symptoms: Mapping[IcdCode, frozenset[str]]
    drugs: Mapping[str, tuple[str, ...]]

    def __post_init__(self) -> None:
        """Odmítne kandidáty bez dosažitelné reference a vadné názvy.

        Raises:
            InvalidInputError: Kandidát nemá kód nebo normalizovaný název.
        """
        covered = set()
        for code in self.diagnoses.keys() | self.symptoms.keys():
            covered.update(self.diagnosis_entities(code))
        for code in self.procedures:
            covered.update(self.procedure_entities(code))
        covered.update(
            Entity(EntityClass.DRUGS, key) for key in self.drug_names.values()
        )
        if missing := sorted(self.candidates - covered):
            names = ", ".join(
                f"{entity.entity_class.value}/{entity.key}" for entity in missing
            )
            msg = f"Kandidáti reference nemají kód nebo název léku: {names}."
            raise InvalidInputError(msg)

    @cached_property
    def drug_names(self) -> Mapping[str, str]:
        """Složí jednoznačné přiřazení normalizovaných názvů k lékům.

        Returns:
            Název léku a klíč jeho entity.

        Raises:
            InvalidInputError: Název není normalizovaný nebo patří dvěma entitám.
        """
        names = {}
        for key, variants in self.drugs.items():
            for name in variants:
                if not name or normalized_drug_name(name) != name:
                    msg = f"Název léku {name!r} entity {key} není neprázdný normalizovaný název."
                    raise InvalidInputError(msg)
                if name in names and names[name] != key:
                    msg = f"Název léku {name!r} patří více entitám."
                    raise InvalidInputError(msg)
                names[name] = key
        return names

    @cached_property
    def candidates(self) -> frozenset[Entity]:
        """Vrátí všechny kandidáty včetně poolu.

        Returns:
            Klíče všech kandidátů.
        """
        return frozenset(
            Entity(cls, key) for cls, keys in self.keys.items() for key in keys
        ) | frozenset(Entity(EntityClass.DIAGNOSES, key) for key in self.pool.prefixes)

    def diagnosis_entities(self, code: IcdCode) -> frozenset[Entity]:
        """Přiřadí předpony a symptomy, jinak kategorii CCS.

        Returns:
            Kandidáti přítomní podle diagnostického kódu.
        """
        entities = set()
        for cls, prefixes in (
            (EntityClass.DIAGNOSES, self.pool),
            (EntityClass.HEALTH_FACTORS, self.factors),
        ):
            if (key := prefixes.key_of(code)) is not None:
                entities.add(Entity(cls, key))
        symptoms = (
            frozenset({group})
            if (group := symptom_group(code)) is not None
            else self.symptoms.get(code, frozenset())
        )
        if (
            not entities
            and not symptoms
            and (key := self.diagnoses.get(code)) is not None
        ):
            entities.add(Entity(EntityClass.DIAGNOSES, key))
        entities.update(Entity(EntityClass.SYMPTOMS, key) for key in symptoms)
        return frozenset(entities) & self.candidates

    def procedure_entities(self, code: IcdCode) -> frozenset[Entity]:
        """Přiřadí kategorii CCS výkonu.

        Returns:
            Kandidát výkonu nebo prázdná množina.
        """
        key = self.procedures.get(code)
        return (
            frozenset({Entity(EntityClass.PROCEDURES, key)}) & self.candidates
            if key is not None
            else frozenset()
        )

    def drug_entities(self, name: str | None) -> frozenset[Entity]:
        """Přiřadí lék podle normalizovaného názvu.

        Returns:
            Kandidát léku nebo prázdná množina.
        """
        key = (
            self.drug_names.get(normalized_drug_name(name))
            if name is not None
            else None
        )
        return (
            frozenset({Entity(EntityClass.DRUGS, key)})
            if key is not None
            else frozenset()
        )


class ReferenceManifest(BaseModel):
    """Otisky vstupů a reference, prostředí a zveřejnitelné agregáty."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    reference_sha256: Sha256
    cohort_sha256: Sha256
    candidates_sha256: Sha256
    terms_sha256: Sha256
    icd_sha256: dict[str, Sha256]
    sources: dict[str, TableProvenance]
    environment: Environment
    notes: int
    counts: dict[EntityClass, dict[str, int]]
    invalid_codes: dict[str, int]


@dataclass(frozen=True)
class ReferenceLabels:
    """Přiřazení odlišných surových hodnot k entitám podle zdrojové tabulky."""

    codes: Mapping[ReferenceTable, Mapping[RawCode, frozenset[Entity]]]
    drugs: Mapping[str | None, frozenset[Entity]]
