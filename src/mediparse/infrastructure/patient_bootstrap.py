"""Percentilový párový bootstrap kvality po pacientech pomocí numpy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from mediparse.domain.bootstrap import Interval, PairedIntervals
from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.quality import QualityEstimate, QualityEstimates, QualityMetric

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import NDArray

    from mediparse.domain.bootstrap import BootstrapPlan
    from mediparse.domain.identity import RowId, SubjectId
    from mediparse.domain.quality import PatientOutcome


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


@dataclass(frozen=True)
class PatientQualityBootstrap:
    """Párové intervaly všech modelů při společném losování pacientů."""

    @staticmethod
    def estimates(
        rows: Mapping[RowId, Mapping[SubjectId, PatientOutcome]],
        pairs: Sequence[tuple[RowId, RowId]],
        plan: BootstrapPlan,
    ) -> QualityEstimates:
        """Převede součty pacientů na bodové, foldové a bootstrapové odhady.

        Returns:
            Deset metrik každého řádku a dvojice v pořadí vstupu.
        """
        order = {row_id: index for index, row_id in enumerate(rows)}
        first = next(iter(rows.values()))
        subjects = sorted(first)
        counts = np.empty((len(subjects), len(rows), len(Diagnosis), 3), dtype=np.int64)
        for row_index, row in enumerate(rows.values()):
            for patient_index, subject in enumerate(subjects):
                counts[patient_index, row_index] = [
                    (
                        row[subject].counts[diagnosis].true_positives,
                        row[subject].counts[diagnosis].false_positives,
                        row[subject].counts[diagnosis].false_negatives,
                    )
                    for diagnosis in Diagnosis
                ]
        packed = np.column_stack((
            counts.reshape(len(subjects), -1),
            [first[subject].notes for subject in subjects],
        ))
        folds = np.asarray([first[subject].fold for subject in subjects])
        point = _quality_metrics(packed.sum(axis=0), len(rows))
        fold_values = _quality_metrics(
            np.asarray(
                [packed[folds == fold].sum(axis=0) for fold in np.unique(folds)],
                dtype=np.int64,
            ),
            len(rows),
        )
        resampled = _quality_metrics(_resampled_totals(packed, plan), len(rows))
        values = (point, fold_values, resampled)
        return QualityEstimates(
            tuple(
                _quality_estimates(
                    *(value[..., index, :] for value in values), plan=plan
                )
                for index in order.values()
            ),
            tuple(
                _quality_estimates(
                    *(
                        value[..., order[row], :] - value[..., order[baseline], :]
                        for value in values
                    ),
                    plan=plan,
                )
                for baseline, row in pairs
            ),
        )


def _quality_metrics(totals: NDArray[np.int64], rows: int) -> NDArray[np.float64]:
    counts = totals[..., :-1].reshape((*totals.shape[:-1], rows, len(Diagnosis), 3))
    f1 = _f1(counts[..., 0], counts[..., 1], counts[..., 2])
    micro = _f1(
        counts[..., 0].sum(axis=-1),
        counts[..., 1].sum(axis=-1),
        counts[..., 2].sum(axis=-1),
    )
    fp = counts[..., 1].sum(axis=-1) / totals[..., -1, None]
    fn = counts[..., 2].sum(axis=-1) / totals[..., -1, None]
    return np.concatenate(
        (f1, np.stack((f1.mean(axis=-1), micro, fn, fp, fn + fp), axis=-1)), axis=-1
    )


def _quality_estimates(
    point: NDArray[np.float64],
    folds: NDArray[np.float64],
    samples: NDArray[np.float64],
    *,
    plan: BootstrapPlan,
) -> tuple[QualityEstimate, ...]:
    tail = (1 - plan.confidence) / 2
    low, high = np.quantile(samples, (tail, 1 - tail), axis=0)
    metrics = [(QualityMetric.F1, diagnosis) for diagnosis in Diagnosis] + [
        (metric, None) for metric in QualityMetric if metric is not QualityMetric.F1
    ]
    return tuple(
        QualityEstimate(
            metric,
            diagnosis,
            float(point[index]),
            Interval(float(low[index]), float(high[index])),
            float(folds[:, index].min()),
            float(folds[:, index].max()),
        )
        for index, (metric, diagnosis) in enumerate(metrics)
    )
