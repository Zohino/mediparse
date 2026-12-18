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

    # Reálný běh S87c (EPYC 7543 → Core Ultra 9 185H) dal maximum 9,06e-5
    # z 276 tisíc skóre foldu; 5e-4 nechá 5,5násobnou rezervu. Jiný model se liší o desetiny.
    SINGLE = 5e-4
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
