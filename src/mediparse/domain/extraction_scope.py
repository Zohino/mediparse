"""Třídy, kategorie výstupu a výběr entit extrakce."""

from collections import Counter
from enum import StrEnum
from typing import Annotated, Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, model_validator

from mediparse.domain.diagnosis import Diagnosis, missing_diagnoses

type NonemptyString = Annotated[str, Field(min_length=1)]

REMAINDER: Final = "remainder"


class EntityScope(StrEnum):
    """Rozsah entit souhrnu."""

    CANDIDATES = "candidates"
    SELECTED = "selected"


class ReferenceTable(StrEnum):
    """Strukturovaný zdroj reference pro extrakci."""

    DIAGNOSES_ICD = "diagnoses_icd"
    PROCEDURES_ICD = "procedures_icd"
    PRESCRIPTIONS = "prescriptions"


class EntityClass(StrEnum):
    """Třída extrahované entity."""

    DIAGNOSES = "diagnoses"
    SYMPTOMS = "symptoms"
    PROCEDURES = "procedures"
    HEALTH_FACTORS = "health_factors"
    DRUGS = "drugs"

    @property
    def reference(self) -> ReferenceTable:
        """Vrátí strukturovaný zdroj třídy.

        Returns:
            Tabulka pro ověřování entity.
        """
        return {
            EntityClass.DIAGNOSES: ReferenceTable.DIAGNOSES_ICD,
            EntityClass.SYMPTOMS: ReferenceTable.DIAGNOSES_ICD,
            EntityClass.PROCEDURES: ReferenceTable.PROCEDURES_ICD,
            EntityClass.HEALTH_FACTORS: ReferenceTable.DIAGNOSES_ICD,
            EntityClass.DRUGS: ReferenceTable.PRESCRIPTIONS,
        }[self]


class OutputCategory(BaseModel):
    """Kategorie výstupu vymezená třídou a oddíly zprávy."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    label_cs: NonemptyString
    entity_class: EntityClass
    reference: ReferenceTable | None
    sections: (
        Literal["remainder"]
        | Annotated[tuple[NonemptyString, ...], Field(min_length=1)]
    )


class ExtractionCategories(BaseModel):
    """Kategorie extrakce validované s kontextem klíčů oddílů lexikonu."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    categories: Annotated[dict[NonemptyString, OutputCategory], Field(min_length=1)]

    @model_validator(mode="after")
    def _sections_in_lexicon_once(self, info: ValidationInfo) -> Self:
        if info.context is None or "sections" not in info.context:
            msg = "ExtractionCategories vyžaduje kontext sections (model_validate*, context=...)"
            raise TypeError(msg)
        used: dict[EntityClass, set[str]] = {
            entity_class: set() for entity_class in EntityClass
        }
        for category in self.categories.values():
            if category.sections == REMAINDER:
                continue
            for section in category.sections:
                if section not in info.context["sections"]:
                    msg = f"Oddíl {section} je mimo lexikon."
                    raise ValueError(msg)
                if section in used[category.entity_class]:
                    msg = (
                        f"Oddíl {section} se ve třídě {category.entity_class} opakuje."
                    )
                    raise ValueError(msg)
                used[category.entity_class].add(section)
        return self

    @model_validator(mode="after")
    def _one_remainder_per_class(self) -> Self:
        remainders = Counter(
            category.entity_class
            for category in self.categories.values()
            if category.sections == REMAINDER
        )
        for entity_class in EntityClass:
            if remainders[entity_class] != 1:
                msg = f"Třída {entity_class} musí mít právě jednu kategorii remainder."
                raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def _references_match(self) -> Self:
        for category in self.categories.values():
            if category.reference is not None:
                # Ověřuje se jen remainder: zpráva bez oddílů kategorií se seznamem
                # (eda/R/entities.R, category_texts). Kategorie se seznamem by se
                # hodnotila nad textem bez vlastních oddílů.
                if category.sections != REMAINDER:
                    msg = "Kategorie s reference musí mít sections remainder."
                    raise ValueError(msg)
                if category.reference != category.entity_class.reference:
                    msg = "Reference musí být zdroj třídy."
                    raise ValueError(msg)
        return self

    def category_of(self, entity_class: EntityClass, section: str | None) -> str:
        """Určí kategorii třídy podle oddílu, jinak její zbytkovou kategorii.

        Returns:
            Klíč kategorie výstupu.
        """
        remainder = ""
        for key, category in self.categories.items():
            if category.entity_class != entity_class:
                continue
            if category.sections == REMAINDER:
                remainder = key
            elif section in category.sections:
                return key
        return remainder

    @property
    def verified(self) -> dict[EntityClass, str]:
        """Vrátí ověřovanou kategorii každé třídy se zdrojem.

        Returns:
            Mapa tříd na klíče kategorií s referencí.
        """
        return {
            category.entity_class: key
            for key, category in self.categories.items()
            if category.reference is not None
        }


class SelectionMeasure(StrEnum):
    """Podmíněný podíl pro výběr entity."""

    CODE_GIVEN_ASSERTION = "code_given_assertion"
    ASSERTION_GIVEN_CODE = "assertion_given_code"


class PoolSelection(BaseModel):
    """Výběr diagnóz poolu; kódy a výrazy klíčů nese config/diagnosis_candidates.json.

    Práh a podíl jsou společné s třídou diagnóz. Výjimkou smí být jen diagnóza
    klasifikace, aby se klasifikace a extrakce daly srovnat na stejných diagnózách.
    """

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    by_threshold: tuple[NonemptyString, ...]
    exceptions: tuple[Diagnosis, ...]

    @model_validator(mode="after")
    def _unique_and_covers_classification(self) -> Self:
        keys = (*self.by_threshold, *self.exceptions)
        if len(keys) != len(set(keys)):
            msg = "Výběr poolu obsahuje duplicitní diagnózy."
            raise ValueError(msg)
        missing = missing_diagnoses(keys)
        if missing:
            msg = f"Ve výběru poolu chybí diagnózy klasifikace: {', '.join(missing)}."
            raise ValueError(msg)
        return self


class EntitySelection(BaseModel):
    """Výběr pro ověřovanou kategorii třídy (ExtractionCategories.verified).

    Diagnózy tvoří entities (kategorie CCS) a pool dohromady.
    Kategorie bez reference berou celý slovník třídy.
    """

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    pool: PoolSelection
    threshold: Annotated[float, Field(gt=0, le=1)]
    measures: dict[EntityClass, SelectionMeasure]
    entities: dict[
        EntityClass,
        Annotated[tuple[NonemptyString, ...], Field(min_length=1)],
    ]

    @model_validator(mode="after")
    def _validate_selection(self) -> Self:
        for name, mapping in (("measures", self.measures), ("entities", self.entities)):
            if set(mapping) != set(EntityClass):
                msg = f"{name} musí obsahovat všechny třídy entit."
                raise ValueError(msg)
        for entities in self.entities.values():
            if len(entities) != len(set(entities)):
                msg = "Výběr obsahuje duplicitní entity ve třídě."
                raise ValueError(msg)
        return self
