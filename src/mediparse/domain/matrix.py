"""Experimentální matice vítězů stupňů a jejich ablací."""

from __future__ import annotations

from collections import Counter
from enum import StrEnum
from types import MappingProxyType
from typing import TYPE_CHECKING, Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, model_validator

from mediparse.domain.identity import RowId, StageName
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.language import Language
from mediparse.domain.model_input import (
    ModelInput,
    TextForm,
    TextPreprocessing,
    ensure_text_form,
)

if TYPE_CHECKING:
    from collections.abc import Iterable


class Ablation(StrEnum):
    """Změna jediné osy vstupu proti referenčnímu řádku."""

    STRIP = "strip"
    NONORM = "nonorm"
    NOVARIANTS = "novariants"
    LEMMATIZED = "lemmatized"

    @property
    def reference(self) -> Ablation | None:
        """Referenční ablace; hlavní řádek označuje None."""
        return Ablation.NONORM if self is Ablation.LEMMATIZED else None


_ABLATION_CHANGES = MappingProxyType({
    Ablation.STRIP: ("strip_diagnostic_sections", True),
    Ablation.NONORM: ("text_preprocessing", TextPreprocessing.NONE),
    Ablation.NOVARIANTS: ("text_preprocessing", TextPreprocessing.NORMALIZED),
    Ablation.LEMMATIZED: ("lemmatized", True),
})


class MatrixRow(BaseModel):
    """Vítěz stupně nebo jeho ablace se stejnými hyperparametry."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    id: RowId
    language: Language
    stage: StageName
    text_form: TextForm
    ablation: Ablation | None = None

    @model_validator(mode="after")
    def _valid_input(self) -> Self:
        ensure_text_form(self.language, self.text_form)
        if self.language is Language.CS and self.ablation is not None:
            msg = "Český řádek nepovoluje ablaci."
            raise ValueError(msg)
        return self

    def input(self, tuned: TextPreprocessing) -> ModelInput:
        """Odvodí vstup z vítěze a reference ablace.

        Returns:
            Validovaný vstup s jedinou změněnou osou proti referenci.

        Raises:
            InvalidInputError: Ablace proti vítězi nemá účinek.
        """
        tuned = self.text_form.preprocessing(tuned)
        main = ModelInput(
            strip_diagnostic_sections=False,
            text_preprocessing=tuned,
            lemmatized=self.text_form.lemmatized,
        )
        if self.ablation is None:
            return main
        if (self.ablation is Ablation.NONORM and not tuned.normalizes) or (
            self.ablation is Ablation.NOVARIANTS and not tuned.rewrites_variants
        ):
            msg = f"Řádek {self.id}: ablace {self.ablation} nemění vstup vítěze."
            raise InvalidInputError(msg)
        values = main.model_dump()
        for ablation in (self.ablation.reference, self.ablation):
            if ablation is not None:
                field, value = _ABLATION_CHANGES[ablation]
                values[field] = value
        return ModelInput.model_validate(values)


class ExperimentMatrix(BaseModel):
    """Všechny deklarované experimenty a invarianty, které musí splňovat společně."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    tuning_trials: PositiveInt
    rows: Annotated[tuple[MatrixRow, ...], Field(min_length=1)]

    def row(self, row_id: RowId) -> MatrixRow:
        """Vybere řádek matice podle identity.

        Returns:
            Jediný deklarovaný řádek s daným id.

        Raises:
            InvalidInputError: Matice požadovaný řádek neobsahuje.
        """
        for row in self.rows:
            if row.id == row_id:
                return row
        msg = f"Řádek {row_id} není v experimentální matici."
        raise InvalidInputError(msg)

    @model_validator(mode="after")
    def _ids_are_unique(self) -> Self:
        duplicates = _duplicates(row.id for row in self.rows)
        if duplicates:
            msg = f"Duplicitní id řádků: {sorted(duplicates)}"
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def _axes_are_unique(self) -> Self:
        duplicates = _duplicates(
            (row.language, row.stage, row.text_form, row.ablation) for row in self.rows
        )
        if duplicates:
            msg = f"Více řádků má stejné osy: {sorted(duplicates, key=repr)}"
            raise ValueError(msg)
        return self


def _duplicates[T](items: Iterable[T]) -> set[T]:
    return {item for item, count in Counter(items).items() if count > 1}
