"""Doména inference modelu: soulad s tréninkem."""

from __future__ import annotations

from dataclasses import replace

import pytest

from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.evaluation import Classification
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.model_inference import (
    ModelMismatchError,
    ensure_predictions_present,
    ensure_same_predictions,
)
from mediparse.domain.scoring_model import ScorePrecision
from tests.model_support import prediction


@pytest.mark.parametrize(
    ("expected_score", "actual_score"),
    [(0.5, 0.5 + 1e-12), (0.0, 1e-12), (1e6, 1e6 + 1e-4)],
)
def test_same_predictions_within_tolerance_pass(
    expected_score: float, actual_score: float
) -> None:
    """Skóre odlišné o zlomek tolerance a stejný label projdou."""
    expected = [prediction("1-DS-1", score=expected_score)]

    ensure_same_predictions(
        expected,
        {
            (expected[0].note_id, expected[0].diagnosis): Classification(
                predicted=expected[0].predicted, score=actual_score
            )
        },
        thresholds=dict.fromkeys(Diagnosis, 0.3),
        precision=ScorePrecision.DOUBLE,
    )


def test_different_label_reports_position_without_identifiers() -> None:
    """Neshoda druhé ze tří syntetických zpráv neprozradí identifikátor."""
    expected = [
        prediction("90000001-DS-1", score=0.5),
        prediction("90000002-DS-1", score=0.5),
        prediction("90000003-DS-1", score=0.5),
    ]
    actual = [
        Classification(predicted=True, score=0.5),
        Classification(predicted=False, score=0.5),
        Classification(predicted=True, score=0.5),
    ]

    with pytest.raises(ModelMismatchError) as raised:
        ensure_same_predictions(
            expected,
            {
                (p.note_id, p.diagnosis): c
                for p, c in zip(expected, actual, strict=True)
            },
            thresholds=dict.fromkeys(Diagnosis, 0.3),
            precision=ScorePrecision.DOUBLE,
        )

    message = str(raised.value)
    assert "2." in message
    assert "3" in message
    assert "9000000" not in message
    assert "DS-" not in message
    assert "True" in message
    assert "False" in message
    assert "0.5" in message
    assert isinstance(raised.value, InvalidInputError)


def test_score_outside_tolerance_reports_position() -> None:
    """Skóre mimo toleranci vyhodí chybu s pořadím a oběma skóre."""
    expected = [
        prediction("1-DS-1", score=0.5),
        prediction("2-DS-1", score=0.5),
    ]
    actual = [
        Classification(predicted=True, score=0.5),
        Classification(predicted=True, score=0.6),
    ]

    with pytest.raises(ModelMismatchError, match=r"2\. predikce z 2.*0\.5.*0\.6"):
        ensure_same_predictions(
            expected,
            {
                (p.note_id, p.diagnosis): c
                for p, c in zip(expected, actual, strict=True)
            },
            thresholds=dict.fromkeys(Diagnosis, 0.3),
            precision=ScorePrecision.DOUBLE,
        )


def test_missing_classification_raises() -> None:
    """Chybějící klasifikace očekávaného klíče je nesoulad."""
    with pytest.raises(ModelMismatchError, match=r"chybí klasifikace 1\. predikce z 1"):
        ensure_same_predictions(
            [prediction("1-DS-1", score=0.5)],
            {},
            thresholds={},
            precision=ScorePrecision.DOUBLE,
        )


def test_empty_predictions_raise() -> None:
    """Prázdné predikce nejsou co ověřit."""
    with pytest.raises(InvalidInputError, match="není co ověřit"):
        ensure_predictions_present([])


@pytest.mark.parametrize(
    ("precision", "expected_score", "actual_score", "passes"),
    [
        (ScorePrecision.SINGLE, -6.0, -6.0 + 2.4e-6, True),
        (ScorePrecision.SINGLE, 0.02, 0.02 + 9e-5, True),
        (ScorePrecision.SINGLE, 0.02, 0.02 + 1.2e-4, False),
        (ScorePrecision.DOUBLE, 0.02, 0.02 + 2e-6, False),
        (ScorePrecision.DOUBLE, 0.02, 0.02 + 2e-9, False),
        (ScorePrecision.SINGLE, -6.0, -6.0 + 5e-4, True),
    ],
)
def test_score_tolerance_depends_on_precision(
    precision: ScorePrecision,
    expected_score: float,
    actual_score: float,
    *,
    passes: bool,
) -> None:
    """Ruční rozdíly skóre rozliší absolutní i relativní toleranci a přesnost modelu."""
    item = prediction("1-DS-1", score=expected_score)
    actual = {
        (item.note_id, item.diagnosis): Classification(item.predicted, actual_score)
    }
    if passes:
        ensure_same_predictions(
            [item],
            actual,
            thresholds=dict.fromkeys(Diagnosis, 0.3),
            precision=precision,
        )
    else:
        with pytest.raises(ModelMismatchError):
            ensure_same_predictions(
                [item],
                actual,
                thresholds=dict.fromkeys(Diagnosis, 0.3),
                precision=precision,
            )


@pytest.mark.parametrize(
    (
        "precision",
        "expected_score",
        "expected_label",
        "actual_score",
        "actual_label",
        "ckd_threshold",
        "passes",
    ),
    [
        (ScorePrecision.SINGLE, 0.29995, False, 0.30001, True, 0.3, True),
        (ScorePrecision.DOUBLE, 0.29995, False, 0.30001, True, 0.3, False),
        (ScorePrecision.SINGLE, 0.5, True, 0.5, False, 0.3, False),
        (ScorePrecision.SINGLE, 0.30002, True, 0.30002, False, 0.3, False),
        (ScorePrecision.SINGLE, 0.29995, False, 0.30001, True, 5.0, False),
    ],
)
def test_different_labels_require_own_scores_and_diagnosis_threshold(  # ruff: ignore[too-many-arguments]
    precision: ScorePrecision,
    expected_score: float,
    *,
    expected_label: bool,
    actual_score: float,
    actual_label: bool,
    ckd_threshold: float,
    passes: bool,
) -> None:
    """Překročení prahu připustí jen správné labely a skóre v toleranci."""
    item = replace(
        prediction("1-DS-1", score=expected_score, diagnosis=Diagnosis.CKD),
        predicted=expected_label,
    )
    actual = {
        (item.note_id, item.diagnosis): Classification(actual_label, actual_score)
    }
    thresholds = dict.fromkeys(Diagnosis, 0.3) | {Diagnosis.CKD: ckd_threshold}
    if passes:
        agreement = ensure_same_predictions(
            [item], actual, thresholds=thresholds, precision=precision
        )
        assert agreement.borderline_labels == 1
    else:
        with pytest.raises(ModelMismatchError):
            ensure_same_predictions(
                [item], actual, thresholds=thresholds, precision=precision
            )


def test_agreement_reports_maximum_over_all_predictions() -> None:
    """Rozdíly 6e-5 a 2e-5 dávají maximum 6e-5 bez přehozených labelů."""
    expected = [prediction("1-DS-1", score=0.5), prediction("2-DS-1", score=0.5)]
    actual = {
        (item.note_id, item.diagnosis): Classification(predicted=True, score=score)
        for item, score in zip(expected, (0.50006, 0.50002), strict=True)
    }
    agreement = ensure_same_predictions(
        expected,
        actual,
        thresholds=dict.fromkeys(Diagnosis, 0.3),
        precision=ScorePrecision.SINGLE,
    )
    assert agreement.borderline_labels == 0
    assert agreement.max_score_difference == pytest.approx(6e-5)


def test_mismatch_reports_global_maximum_without_identifiers() -> None:
    """První nesoulad vypíše maximum i z následujících predikcí."""
    expected = [prediction(f"9000000{i}-DS-1", score=0.5) for i in (1, 2, 3)]
    actual = {
        (item.note_id, item.diagnosis): Classification(predicted=True, score=score)
        for item, score in zip(expected, (0.6, 0.9, 0.5), strict=True)
    }
    with pytest.raises(ModelMismatchError) as raised:
        ensure_same_predictions(
            expected,
            actual,
            thresholds=dict.fromkeys(Diagnosis, 0.3),
            precision=ScorePrecision.SINGLE,
        )
    message = str(raised.value)
    assert "1. predikce z 3" in message
    assert message.endswith("Největší rozdíl skóre: 4.0e-01, tolerance: 1.0e-04.")
    assert all(item.note_id not in message for item in expected)
