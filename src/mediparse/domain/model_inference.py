"""Soulad predikcí uloženého modelu s tréninkem."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Final

from mediparse.domain.inputs import InvalidInputError

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from mediparse.domain.diagnosis import Diagnosis
    from mediparse.domain.evaluation import Classification, Prediction

TOLERANCE: Final = 1e-9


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
) -> None:
    """Ověří, že znovu načtený model dává stejné predikce jako při tréninku.

    Skóre se porovnává s tolerancí, protože determinismus platí v mezích, ne bit
    po bitu.

    Args:
        expected: Predikce zapsané při tréninku.
        actual: Klasifikace podle klíče zprávy a diagnózy.

    Raises:
        ModelMismatchError: Počty se liší, nebo se u některé zprávy liší label
            či skóre.
    """
    for position, item in enumerate(expected, 1):
        result = actual.get((item.note_id, item.diagnosis))
        if result is None:
            msg = f"Nesoulad: chybí klasifikace {position}. predikce z {len(expected)}."
            raise ModelMismatchError(msg)
        same_score = math.isclose(
            item.score, result.score, rel_tol=TOLERANCE, abs_tol=TOLERANCE
        )
        if item.predicted == result.predicted and same_score:
            continue
        # note_id nese subject_id pacienta MIMIC; hláška ani log ho nesmí nést.
        msg = (
            f"Nesoulad u {position}. predikce z {len(expected)}: "
            f"při tréninku label {item.predicted} "
            f"a skóre {item.score}, po načtení modelu label {result.predicted} "
            f"a skóre {result.score}."
        )
        raise ModelMismatchError(msg)
