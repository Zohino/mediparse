"""Souhrn smoketestu předá metriky a kladnou ukázku před zápornou."""

from unittest.mock import Mock

from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.input_note import InputNote
from mediparse.domain.language import Language
from mediparse.synthetic.application.smoketest_summary import SmoketestSummary
from tests.model_support import prediction


def test_report_carries_metrics_and_demo_examples() -> None:
    """Výsledek zachová metriky z portu a ručně určené pořadí ukázek."""
    metrics, predictions, cohort = Mock(), Mock(), Mock()
    metrics.read.return_value = (Mock(),)
    positive = prediction("2-DS-1", score=0.5)
    negative = prediction("1-DS-1", score=-0.5)
    predictions.read.return_value = (positive, negative)
    cohort.read.return_value = (
        InputNote("2-DS-1", 2, Language.EN, "text", frozenset({Diagnosis.DIABETES})),
        InputNote("1-DS-1", 1, Language.EN, "text", frozenset()),
    )

    report = SmoketestSummary(metrics, predictions, cohort).run()

    assert report.metrics is metrics.read.return_value
    assert report.examples == ((positive, True), (negative, False))
