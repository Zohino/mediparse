"""Pacientské dělení zpráv a matice labelů pro více diagnóz."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.split import held_out_patients

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy import ndarray

    from mediparse.domain.identity import SubjectId
    from mediparse.domain.input_note import InputNote
    from mediparse.domain.seed import Seed


@dataclass(frozen=True)
class StratifiedGroupFolds:
    """Stratifikované rozdělení pacientů do částí; pacient je celý v jedné."""

    @staticmethod
    def partition(
        subjects: Sequence[SubjectId],
        strata: Sequence[int],
        parts: int,
        seed: Seed,
    ) -> tuple[frozenset[SubjectId], ...]:
        """Rozloží pacienty do částí podle třídy stratifikace jejich zpráv.

        Args:
            subjects: Pacient každé zprávy.
            strata: Třída stratifikace každé zprávy ze stejného pořadí.
            parts: Počet částí dělení.
            seed: Seed náhodného rozložení.

        Returns:
            Množina pacientů testovací části každého dělení.
        """
        splitter = StratifiedGroupKFold(n_splits=parts, shuffle=True, random_state=seed)
        partitions = splitter.split(list(subjects), list(strata), list(subjects))
        return tuple(
            frozenset(subjects[index] for index in test) for _, test in partitions
        )


def holdout_mask(notes: Sequence[InputNote], parts: int, seed: Seed) -> ndarray:
    """Vybere stratifikovanou odloženou část celých pacientů.

    Returns:
        Boolovská maska zpráv první části rozdělení.

    Raises:
        InvalidInputError: Pacientů je méně než částí dělení.
    """
    subjects = [note.subject_id for note in notes]
    held = held_out_patients(notes, parts, seed, StratifiedGroupFolds.partition)
    return np.array([subject in held for subject in subjects], dtype=bool)


def label_matrix(notes: Sequence[InputNote]) -> ndarray:
    """Složí boolovské labely se sloupci v pořadí diagnóz.

    Returns:
        Matice zpráv krát diagnóz.
    """
    return np.array(
        [[note.has_label(d) for d in Diagnosis] for note in notes], dtype=bool
    )
