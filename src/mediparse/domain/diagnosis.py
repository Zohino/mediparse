"""Diagnóza, jejíž přítomnost nese jeden binární label.

``PerDiagnosis`` je typ pro hodnotu každé diagnózy pětice; pydantic ho načte jako ``dict``.
"""

from collections.abc import Iterable, Mapping
from enum import StrEnum
from typing import Annotated

from pydantic import AfterValidator


class Diagnosis(StrEnum):
    """Diagnóza, jejíž přítomnost nese jeden binární label."""

    DIABETES = "diabetes"
    COPD = "copd"
    CKD = "ckd"
    PNEUMONIA = "pneumonia"
    ATRIAL_FIBRILLATION = "atrial_fibrillation"


def missing_diagnoses(keys: Iterable[str]) -> list[Diagnosis]:
    """Vrátí chybějící diagnózy klasifikační pětice v abecedním pořadí.

    Args:
        keys: Klíče přítomných diagnóz.

    Returns:
        Seřazené diagnózy pětice, které mezi klíči chybí.
    """
    return sorted(set(Diagnosis) - set(keys))


def _covers_all_diagnoses[T](value: Mapping[Diagnosis, T]) -> Mapping[Diagnosis, T]:
    missing = missing_diagnoses(value)
    if missing:
        msg = f"Chybí diagnózy: {', '.join(missing)}."
        raise ValueError(msg)
    return value


type PerDiagnosis[T] = Annotated[
    Mapping[Diagnosis, T], AfterValidator(_covers_all_diagnoses)
]
