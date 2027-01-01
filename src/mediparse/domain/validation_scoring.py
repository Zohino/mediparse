"""Původ validačních skóre a jejich soulad s prahy tréninku."""

from __future__ import annotations

from math import isclose
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, PositiveInt

from mediparse.domain.digest import Sha256
from mediparse.domain.environment import Environment
from mediparse.domain.inputs import InvalidInputError

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from mediparse.domain.diagnosis import Diagnosis
    from mediparse.domain.scoring_model import ScorePrecision


class ValidationManifest(BaseModel):
    """Otisky vstupů a výstupu opakovaného skórování validace."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    training_manifest_sha256: Sha256
    model_files_sha256: Sha256
    dataset_sha256: Sha256
    split_sha256: Sha256
    lemmas_sha256: Sha256 | None
    scores_sha256: Sha256
    validation_notes: PositiveInt
    environment: Environment


def ensure_validation_thresholds(
    scores: Mapping[Diagnosis, Sequence[float]],
    thresholds: Mapping[Diagnosis, float],
    precision: ScorePrecision,
) -> None:
    """Ověří, že každý práh pochází z některého skóre validace.

    Raises:
        InvalidInputError: Prah nemá odpovídající validační skóre v toleranci modelu.
    """
    for diagnosis, threshold in thresholds.items():
        if not any(
            isclose(value, threshold, rel_tol=0, abs_tol=precision.value)
            for value in scores[diagnosis]
        ):
            msg = "Prah tréninku neodpovídá validačním skóre."
            raise InvalidInputError(msg)
