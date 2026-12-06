"""Trénink modelu: config a výsledek běhu pro pět diagnóz."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field

from mediparse.domain.identity import RowId
from mediparse.domain.model_input import ModelInput, TextPreprocessing
from mediparse.domain.representation import Device
from mediparse.domain.seed import Seed
from mediparse.domain.tuning import ParamValue

if TYPE_CHECKING:
    from mediparse.domain.diagnosis import Diagnosis
    from mediparse.domain.matrix import MatrixRow
    from mediparse.domain.split import SplitConfig


class TrainingSettings(BaseModel):
    """Provozní nastavení a původ doladění podle režimu pipeline."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    seed: Seed
    validation_parts: Annotated[int, Field(ge=2)]
    network_device: Device
    refinement_data: Literal["same", "foreign"]


class TrainingConfig(BaseModel):
    """Pevné parametry řádku, testovací fold a vnitřní část pro práh a stop."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    row_id: RowId
    seed: Seed
    fold: Annotated[int, Field(ge=0)]
    parameters: dict[str, ParamValue]
    validation_parts: Annotated[int, Field(ge=2)]
    input: ModelInput

    @classmethod
    def for_row(
        cls,
        row: MatrixRow,
        *,
        fold: int,
        settings: TrainingSettings,
        parameters: dict[str, ParamValue],
        tuned: TextPreprocessing,
    ) -> Self:
        """Složí config řádku s parametry vítěze doladění.

        Returns:
            Validovaný config pro jediný fold.
        """
        return cls(
            row_id=row.id,
            fold=fold,
            seed=settings.seed,
            validation_parts=settings.validation_parts,
            parameters=parameters,
            input=row.input(tuned),
        )


@dataclass(frozen=True)
class TrainingReport:
    """Výsledek fitu: velikosti fit/validace/testu, původ splitu, prahy, konvergence a epocha."""

    fit_notes: int
    validation_notes: int
    test_notes: int
    split_config: SplitConfig
    split_sha256: str
    thresholds: dict[Diagnosis, float]
    converged: bool
    best_epoch: int | None
