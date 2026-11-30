"""Společná kontrola tříd binárních estimátorů."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy import ndarray

BINARY_CLASS_COUNT: Final = 2


def binary_classes(labels: Sequence[bool] | ndarray, estimator: str) -> ndarray:
    """Vrátí seřazené třídy binárního estimátoru.

    Args:
        labels: Tréninkové labely.
        estimator: Jméno estimátoru pro chybovou zprávu.

    Returns:
        Dvě unikátní třídy v pořadí numpy.unique.

    Raises:
        ValueError: Labely neobsahují právě dvě třídy.
    """
    classes = np.unique(labels)
    if len(classes) != BINARY_CLASS_COUNT:
        msg = f"{estimator} vyžaduje právě dvě třídy."
        raise ValueError(msg)
    return classes
