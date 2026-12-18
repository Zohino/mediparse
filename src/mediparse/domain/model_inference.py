"""Soulad predikcí uloženého modelu s tréninkem."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Final

from pydantic import BaseModel, ConfigDict, Field

from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.seed import Seed
from mediparse.domain.tuning import predicts_at_threshold

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from mediparse.domain.diagnosis import Diagnosis
    from mediparse.domain.evaluation import Classification, Prediction
    from mediparse.domain.scoring_model import ScorePrecision


class VerificationSample(BaseModel):
    """Velikost a seed vzorku zpráv pro ověření souladu."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    notes: Annotated[int, Field(ge=1)]
    seed: Seed


# Jiný model se liší na každé zprávě; 1000 zpráv zachytí vadu aspoň 0,3 % zpráv
# s pravděpodobností 95 % a u sítě stojí přibližně minutu místo hodiny celého foldu.
# Latence je preregistrovaná část rozhodovacího pravidla, ověření technická kontrola;
# oddělené plány drží, že změna měření nezmění ověření a naopak.
VERIFICATION_SAMPLE: Final = VerificationSample(notes=1000, seed=0)


@dataclass(frozen=True)
class PredictionAgreement:
    """Souhrn numerického souladu a přehozených labelů u prahu."""

    borderline_labels: int
    max_score_difference: float


class ModelMismatchError(InvalidInputError):
    """Uložený model dává jiné predikce než model při tréninku."""


def ensure_predictions_present(expected: Sequence[Prediction]) -> None:
    """Ověří, že predikce z tréninku nejsou prázdné.

    Args:
        expected: Predikce zapsané při tréninku.

    Raises:
        InvalidInputError: Predikce jsou prázdné, není co ověřit.
    """
    if expected:
        return
    msg = "Soubor predikcí je prázdný, není co ověřit."
    raise InvalidInputError(msg)


def ensure_same_predictions(
    expected: Sequence[Prediction],
    actual: Mapping[tuple[str, Diagnosis], Classification],
    *,
    thresholds: Mapping[Diagnosis, float],
    precision: ScorePrecision,
) -> PredictionAgreement:
    """Ověří soulad predikcí znovu načteného modelu s tréninkem.

    Rozdílný label projde, jen když jsou skóre v toleranci a oba labely
    odpovídají vlastnímu skóre a prahu diagnózy. Skóre se porovnává s tolerancí,
    protože determinismus platí v mezích, ne bit po bitu.

    Args:
        expected: Predikce zapsané při tréninku.
        actual: Klasifikace podle klíče zprávy a diagnózy.
        thresholds: Prahy diagnóz z manifestu tréninku.
        precision: Přesnost skóre modelu a její tolerance.

    Returns:
        Počet přehozených labelů a největší absolutní rozdíl skóre.

    Raises:
        ModelMismatchError: Chybí klasifikace očekávaného klíče, skóre je mimo
            toleranci, nebo rozdílný label neodpovídá skóre a prahu.
    """
    for position, item in enumerate(expected, 1):
        result = actual.get((item.note_id, item.diagnosis))
        if result is None:
            msg = f"Nesoulad: chybí klasifikace {position}. predikce z {len(expected)}."
            raise ModelMismatchError(msg)
    max_difference = max(
        abs(item.score - actual[item.note_id, item.diagnosis].score)
        for item in expected
    )
    tolerance = precision.value
    borderline_labels = 0
    for position, item in enumerate(expected, 1):
        result = actual[item.note_id, item.diagnosis]
        # Odečítání příspěvků float32 drží chybu i u skóre kolem nuly.
        same_score = math.isclose(
            item.score, result.score, rel_tol=tolerance, abs_tol=tolerance
        )
        same_label = item.predicted == result.predicted
        consistent_labels = same_label or all(
            side.predicted
            == predicts_at_threshold(side.score, thresholds[item.diagnosis])
            for side in (item, result)
        )
        if same_score and consistent_labels:
            borderline_labels += not same_label
            continue
        # note_id nese subject_id pacienta MIMIC; hláška ani log ho nesmí nést.
        msg = (
            f"Nesoulad u {position}. predikce z {len(expected)}: "
            f"při tréninku label {item.predicted} "
            f"a skóre {item.score}, po načtení modelu label {result.predicted} "
            f"a skóre {result.score}."
            f" Největší rozdíl skóre: {max_difference:.1e}, tolerance: {tolerance:.1e}."
        )
        raise ModelMismatchError(msg)
    return PredictionAgreement(borderline_labels, max_difference)
