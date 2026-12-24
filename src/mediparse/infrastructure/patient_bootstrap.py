"""Percentilový párový bootstrap F1 po pacientech pomocí numpy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from mediparse.domain.bootstrap import Interval, PairedIntervals

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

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
    ) -> PairedIntervals:
        """Převzorkuje pacienty a vrátí intervaly F1 a párového rozdílu.

        Returns:
            Percentilové intervaly podle plánu.
        """
        patients, inverse = np.unique(subjects, return_inverse=True)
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
            tp, fp, fn = _resampled_totals(counts, plan).T
            scores.append(_f1(tp, fp, fn))
        tail = (1 - plan.confidence) / 2
        intervals = [
            Interval(*np.quantile(values, (tail, 1 - tail)).tolist())
            for values in (*scores, scores[1] - scores[0])
        ]
        return PairedIntervals(*intervals)


def _resampled_totals(
    counts: NDArray[np.int64], plan: BootstrapPlan
) -> NDArray[np.int64]:
    rng = np.random.default_rng(plan.seed)
    patients = len(counts)
    # Matice losování všech replikací by u 120 tisíc pacientů zabrala desítky GB.
    # Postupná volání generátoru zachovávají losy jediného maticového volání.
    return np.asarray([
        np.bincount(rng.integers(0, patients, patients), minlength=patients) @ counts
        for _ in range(plan.resamples)
    ])


def _f1(
    tp: NDArray[np.int64], fp: NDArray[np.int64], fn: NDArray[np.int64]
) -> NDArray[np.float64]:
    denominator = 2 * tp + fp + fn
    return np.divide(
        2 * tp,
        denominator,
        out=np.zeros_like(denominator, dtype=float),
        where=denominator != 0,
    )
