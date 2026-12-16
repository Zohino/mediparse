"""Skórovací model a oddělená diagnostika jeho skutečného tréninku."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from mediparse.domain.diagnosis import Diagnosis


class ScorePrecision(Enum):
    """Přesnost skóre modelu s tolerancí numerického souladu."""

    # Sonda kernelů CPU dala až 8,6e-6 z 15 tisíc skóre; fold má 276 tisíc,
    # takže 1e-5 by byla těsná i při zhruba sedmi platných číslicích float32.
    SINGLE = 1e-4
    DOUBLE = 1e-9


class ScoringModel(Protocol):
    """Naučené skórování pěti diagnóz bez diagnostiky tréninku."""

    def scores(self, texts: Sequence[str]) -> Mapping[Diagnosis, tuple[float, ...]]:
        """Vrátí skóre v pořadí textů pro každou diagnózu."""


@dataclass(frozen=True)
class FittedBranch[M: ScoringModel]:
    """Model a diagnostika jednoho skutečně provedeného fitu."""

    model: M
    converged: bool
    best_epoch: int | None

    def scores(self, texts: Sequence[str]) -> Mapping[Diagnosis, tuple[float, ...]]:
        """Deleguje skórování naučenému modelu.

        Returns:
            Skóre v pořadí textů pro každou diagnózu.
        """
        return self.model.scores(texts)
