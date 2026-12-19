"""Ruční počty neshod a regrese shodných součtů FN."""

from dataclasses import replace

import pytest

from mediparse.domain.evaluation import DecisionMetrics, DiagnosisMetrics
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.mismatches import count_mismatches
from mediparse.domain.total_cost import czk_per_avoided
from tests.manifest_support import METRIC_ROWS


def metric(
    notes: int, positives: int, recall: float, accuracy: float
) -> DiagnosisMetrics:
    """Složí metriky s ručně zvolenými počty.

    Returns:
        Metriky jedné diagnózy.
    """
    return replace(
        METRIC_ROWS[0],
        test_notes=notes,
        test_positives=positives,
        decision=DecisionMetrics(
            precision=0.5, recall=recall, f1=0.5, accuracy=accuracy
        ),
    )


def test_manual_mismatches() -> None:
    """Dvě diagnózy mají 8 FN a 3 FP na 40 zpráv."""
    result = count_mismatches((metric(40, 12, 0.75, 0.875), metric(40, 10, 0.5, 0.85)))
    assert (result.notes, result.false_negatives, result.false_positives) == (40, 8, 3)
    assert result.false_negatives_per_note == pytest.approx(0.2)
    assert result.false_positives_per_note == pytest.approx(0.075)
    assert result.total_per_note == pytest.approx(0.275)


def test_equal_counts_have_no_incremental_price() -> None:
    """Jiné rozložení 29 294 FN nemůže vytvořit nepatrný rozdíl poměrů."""
    counts = ((4898, 5556, 4590, 7004, 7246), (4891, 5563, 4590, 7004, 7246))
    results = []
    for false_negatives in counts:
        result = count_mismatches(
            tuple(
                metric(276338, positives, 1 - fn / positives, 1 - fn / 276338)
                for positives, fn in zip(
                    (15000, 40000, 30000, 35000, 20000), false_negatives, strict=True
                )
            )
        )
        assert (result.false_negatives, result.false_positives) == (29294, 0)
        results.append(result)
    assert (
        czk_per_avoided(
            1.0,
            results[0].false_negatives_per_note - results[1].false_negatives_per_note,
        )
        is None
    )


@pytest.mark.parametrize("notes", [(), (40, 41)])
def test_inconsistent_test_sizes_are_refused(notes: tuple[int, ...]) -> None:
    """Prázdné metriky a různé velikosti testu mají doménovou chybu."""
    with pytest.raises(
        InvalidInputError,
        match="Metriky diagnóz musí mít stejný počet testovacích zpráv",
    ):
        count_mismatches(tuple(metric(n, 12, 0.75, 0.875) for n in notes))
