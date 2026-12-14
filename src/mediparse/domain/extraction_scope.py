"""Třídy, kategorie výstupu a výběr entit extrakce."""

from enum import StrEnum
from typing import Annotated, Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, model_validator

REMAINDER: Final = "remainder"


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
            EntityClass.DRUGS: ReferenceTable.PRESCRIPTIONS,
        }[self]


class OutputCategory(BaseModel):
    """Kategorie výstupu vymezená třídou a oddíly zprávy."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    label_cs: Annotated[str, Field(min_length=1)]
    entity_class: EntityClass
    reference: ReferenceTable | None
    sections: (
        Literal["remainder"]
        | Annotated[
            tuple[Annotated[str, Field(min_length=1)], ...], Field(min_length=1)
        ]
    )


class ExtractionCategories(BaseModel):
    """Kategorie extrakce validované s kontextem klíčů oddílů lexikonu."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    categories: Annotated[
        dict[Annotated[str, Field(min_length=1)], OutputCategory], Field(min_length=1)
    ]

    @model_validator(mode="after")
    def _validate_categories(self, info: ValidationInfo) -> Self:
        if info.context is None or "sections" not in info.context:
            msg = "ExtractionCategories vyžaduje kontext sections (model_validate*, context=...)"
            raise TypeError(msg)
        if {category.entity_class for category in self.categories.values()} != set(
            EntityClass
        ):
            msg = "Kategorie musí obsahovat všechny třídy entit."
            raise ValueError(msg)
        for entity_class in EntityClass:
            categories = [
                category
                for category in self.categories.values()
                if category.entity_class == entity_class
            ]
            if sum(category.sections == REMAINDER for category in categories) != 1:
                msg = f"Třída {entity_class} musí mít právě jednu kategorii remainder."
                raise ValueError(msg)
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
    def _references_match(self) -> Self:
        for category in self.categories.values():
            if category.reference is not None:
                # Text kategorií se seznamem se nevyřezává: reference by hodnotila text bez vlastních oddílů.
                if category.sections != REMAINDER:
                    msg = "Kategorie s reference musí mít sections remainder."
                    raise ValueError(msg)
                if category.reference != category.entity_class.reference:
                    msg = "Reference musí být zdroj třídy."
                    raise ValueError(msg)
        return self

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


class EntitySelection(BaseModel):
    """Výběr pro ověřovanou kategorii třídy (ExtractionCategories.verified).

    Kategorie bez reference berou celý slovník třídy.
    """

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    threshold: Annotated[float, Field(gt=0, le=1)]
    measures: dict[EntityClass, SelectionMeasure]
    entities: dict[
        EntityClass,
        Annotated[tuple[Annotated[str, Field(min_length=1)], ...], Field(min_length=1)],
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
