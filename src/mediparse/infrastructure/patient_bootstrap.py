"""Percentilový párový bootstrap F1 po pacientech pomocí numpy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from mediparse.domain.assertion_evaluation import F1Intervals
from mediparse.domain.bootstrap import Interval

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mediparse.domain.bootstrap import BootstrapPlan
    from mediparse.domain.identity import SubjectId


@dataclass(frozen=True)
class PatientF1Bootstrap:
    """Odhad nejistoty při zachování všech míst pacienta pohromadě."""

    @staticmethod
    def intervals(
        subjects: Sequence[SubjectId],
        truth: Sequence[bool],
        baseline: Sequence[bool],
        tuned: Sequence[bool],
        plan: BootstrapPlan,
    ) -> F1Intervals:
        """Převzorkuje pacienty a vrátí intervaly F1 a párového rozdílu.

        Returns:
            Percentilové intervaly podle plánu.
        """
        patients, inverse = np.unique(subjects, return_inverse=True)
        sampled = np.random.default_rng(plan.seed).integers(
            0, len(patients), (plan.resamples, len(patients))
        )
        actual = np.asarray(truth, dtype=bool)
        scores = []
        for predictions in (baseline, tuned):
            predicted = np.asarray(predictions, dtype=bool)
            counts = np.zeros((len(patients), 3), dtype=np.int64)
            np.add.at(
                counts,
                inverse,
                np.column_stack((
                    actual & predicted,
                    ~actual & predicted,
                    actual & ~predicted,
                )),
            )
            tp, fp, fn = counts[sampled].sum(axis=1).T
            denominator = 2 * tp + fp + fn
            scores.append(
                np.divide(
                    2 * tp,
                    denominator,
                    out=np.zeros(plan.resamples),
                    where=denominator != 0,
                )
            )
        tail = (1 - plan.confidence) / 2
        intervals = [
            Interval(
                *map(float, np.quantile(values, (tail, (1 + plan.confidence) / 2)))
            )
            for values in (*scores, scores[1] - scores[0])
        ]
        return F1Intervals(*intervals)
