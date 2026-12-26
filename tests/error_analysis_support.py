"""Konstruované zprávy a evaluace FX pro rozbor chyb klasifikace."""

from __future__ import annotations

from dataclasses import replace
from itertools import product
from typing import TYPE_CHECKING
from unittest.mock import Mock

from mediparse.application.error_analysis import ErrorAnalysis
from mediparse.application.predicted_rows import PredictedRow, PredictionFile
from mediparse.application.run_table import EvaluatedRow
from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.evaluation import Prediction
from mediparse.domain.gazetteer_search import GazetteerSearch
from mediparse.domain.input_note import InputNote
from mediparse.domain.language import Language
from mediparse.domain.run_manifest import EvaluatedFold
from mediparse.infrastructure.diagnosis_candidates_file import load_diagnosis_variants
from tests.manifest_support import METRIC_ROWS, evaluation_manifest
from tests.support import REPOSITORY_DIAGNOSIS_CANDIDATES, FixedArtifact, FixedInput
from tests.test_classification_errors import diagnosis_mentions

if TYPE_CHECKING:
    from mediparse.domain.gazetteer import Gazetteer


def error_step(gazetteer: Gazetteer) -> ErrorAnalysis:
    """Složí dva řádky a osm zpráv ručně zadané tabulky FX.

    Returns:
        Use case s paměťovými zdroji a zapisovači.
    """
    texts = (
        "Patient has pneumonia.",
        "Patient has PNA. PNA was treated.",
        "No pneumonia.",
        "Routine visit.",
        "Possible pneumonia.",
        "Routine visit.",
        "Seen for pna.",
        "No pneumonia.",
    )
    notes = tuple(
        InputNote(
            f"{index + 1}-DS-1",
            index + 1,
            Language.EN,
            text,
            frozenset({Diagnosis.PNEUMONIA}) if index in {0, 5, 6} else frozenset(),
        )
        for index, text in enumerate(texts)
    )
    rows = []
    for row_id, predicted_indices, accuracy, precision, digest in (
        ("en-classical", {0, 1, 2, 3, 4}, 0.25, 0.2, "d"),
        ("en-classical-novariants", {0, 3}, 0.625, 0.5, "e"),
    ):
        metrics = tuple(
            replace(
                METRIC_ROWS[0],
                row_id=row_id,
                diagnosis=diagnosis,
                test_notes=8,
                test_positives=3 if diagnosis is Diagnosis.PNEUMONIA else 0,
                decision=replace(
                    METRIC_ROWS[0].decision,
                    accuracy=accuracy if diagnosis is Diagnosis.PNEUMONIA else 1.0,
                    recall=1 / 3 if diagnosis is Diagnosis.PNEUMONIA else 0.0,
                    precision=precision if diagnosis is Diagnosis.PNEUMONIA else 0.0,
                ),
            )
            for diagnosis in Diagnosis
        )
        manifest = evaluation_manifest().model_copy(
            update={
                "row_id": row_id,
                "metrics_sha256": digest * 64,
                "folds": tuple(
                    EvaluatedFold(
                        fold=fold,
                        training_manifest_sha256="f" * 64,
                        predictions_sha256=str(fold + 1) * 64,
                    )
                    for fold in range(2)
                ),
            }
        )
        predictions = tuple(
            Prediction(
                row_id,
                index // 4,
                note.note_id,
                note.subject_id,
                diagnosis,
                diagnosis is Diagnosis.PNEUMONIA and index in predicted_indices,
                0.5,
            )
            for (index, note), diagnosis in product(enumerate(notes), Diagnosis)
        )
        rows.append(
            PredictedRow(
                EvaluatedRow(
                    FixedInput(manifest, sha256=digest * 64),
                    Mock(read=Mock(return_value=metrics)),
                    FixedArtifact(digest=manifest.metrics_sha256),
                ),
                tuple(
                    PredictionFile(
                        Mock(
                            read=Mock(
                                return_value=tuple(
                                    p for p in predictions if p.fold == fold.fold
                                )
                            )
                        ),
                        FixedArtifact(digest=fold.predictions_sha256),
                    )
                    for fold in manifest.folds
                ),
            )
        )
    manifest = rows[0].evaluated.manifest.read().value
    return ErrorAnalysis(
        rows=rows,
        notes=Mock(stream=Mock(side_effect=lambda: iter(notes))),
        cohort_file=FixedArtifact(digest=manifest.dataset_sha256),
        finder=GazetteerSearch(gazetteer),
        mentions=diagnosis_mentions(gazetteer),
        variants=load_diagnosis_variants(REPOSITORY_DIAGNOSIS_CANDIDATES),
        configs={"terms": FixedArtifact()},
        mention_sink=Mock(),
        variant_sink=Mock(),
        example_sink=Mock(),
        mention_file=FixedArtifact(),
        variant_file=FixedArtifact(),
        example_file=FixedArtifact(),
        environment=Mock(capture=Mock(return_value=manifest.environment)),
        manifest=Mock(),
    )
