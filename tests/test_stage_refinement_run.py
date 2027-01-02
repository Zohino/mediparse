"""Provenance a úplný souhrn doladění přes paměťové porty."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING, cast
from unittest.mock import Mock

import pytest

from mediparse.application.stage_refinement_run import StageRefinementRun
from mediparse.application.stage_tuning_run import StageTuningRun
from mediparse.domain.digest import Loaded
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.language import Language
from mediparse.domain.model_input import TextForm
from mediparse.domain.run_manifest import DiagnosticStrip
from mediparse.domain.stage_refinement import Bounds, RefinementConfig, RefinementInputs
from mediparse.domain.stage_tuning import StageTuningConfig
from mediparse.infrastructure.matrix_manifest import load_matrix
from tests.screening_support import notes
from tests.stage_run_support import (
    ENVIRONMENT,
    assert_run_provenance,
    encoder_stage_config,
    run_services,
)
from tests.support import REPOSITORY_MATRIX

if TYPE_CHECKING:
    from mediparse.domain.run_manifest import (
        StageRefinementManifest,
        StageTuningManifest,
    )


def screening_inputs(
    *, strip: DiagnosticStrip | None = None, min_df_high: int = 3
) -> RefinementInputs:
    """Připraví předkolo na paměťových portech se specifikací encoderu.

    Returns:
        Vstupy doladění s konzistentní návazností a rozpočtem tří pokusů.
    """
    services, workspace = run_services(strip=strip)
    manifests: list[StageTuningManifest] = []
    stage = Loaded(
        encoder_stage_config().model_copy(
            update={"strip_diagnostic_sections": strip is not None}
        ),
        "b" * 64,
        "stage",
    )
    StageTuningRun(
        inputs=Mock(read=Mock(return_value=stage)),
        services=services,
        manifest=Mock(write=manifests.append),
    ).run()
    matrix = load_matrix(REPOSITORY_MATRIX)
    matrix = matrix.model_copy(
        update={
            "tuning_trials": 3,
        }
    )
    return RefinementInputs(
        stage=stage,
        refinement=Loaded(
            RefinementConfig(
                random_startup_trials=1, widened={"r1.min_df": Bounds(high=min_df_high)}
            ),
            "c" * 64,
            "refinement",
        ),
        matrix=Loaded(matrix, "f" * 64, "matrix"),
        screening=Loaded(
            tuple(workspace.progress.return_value.records), "d" * 64, "screening"
        ),
        screening_manifest=Loaded(manifests[0], "a" * 64, "screening manifest"),
    )


@pytest.mark.parametrize(
    "strip",
    [None, DiagnosticStrip(sections=("discharge_diagnosis",), lexicon_sha256="e" * 64)],
)
def test_refinement_preserves_port_values_and_logs_summary(
    caplog: pytest.LogCaptureFixture,
    strip: DiagnosticStrip | None,
) -> None:
    """Doladění zachová encoder, předané prostředí, normalizace a výstupní otisky."""
    inputs = screening_inputs(strip=strip)
    expected_body = encoder_stage_config().model_dump(mode="json")
    expected_body["strip_diagnostic_sections"] = strip is not None
    expected_body["representations"][1]["space"]["params"][2]["high"] = 3
    expected_config = StageTuningConfig.model_validate_json(json.dumps(expected_body))
    expected_study = expected_config.model_copy(
        update={
            "representations": (expected_config.representations[0],),
            "families": (expected_config.families[0],),
            "subsample_parts": 1,
            "concurrent_trials": 1,
            "trials": 3,
            "random_startup_trials": 1,
        }
    )
    caplog.set_level("INFO", logger="mediparse.application.stage_refinement_run")
    services, workspace = run_services(strip=strip)
    manifests: list[StageRefinementManifest] = []
    StageRefinementRun(
        language=Language.EN,
        text_form=TextForm.DICTIONARY,
        inputs=Mock(read=Mock(return_value=inputs)),
        services=services,
        manifest=Mock(write=manifests.append),
    ).run()
    (manifest,) = manifests
    assert_run_provenance(manifest, workspace)
    cast("Mock", services.corpora.load).assert_called_once_with(
        language=Language.EN,
        lemmatized=False,
        strip_diagnostic_sections=strip is not None,
    )
    cast("Mock", services.environments.prepare).assert_called_once_with(expected_config)
    assert workspace.scorer.call_args.args[0] == expected_config
    workspace.progress.assert_called_once_with("a" * 64, ENVIRONMENT)
    cast("Mock", services.searches.describe).assert_called_once_with(expected_study)
    assert manifest.diagnostic_strip == strip
    assert [
        record.getMessage()
        for record in caplog.records
        if record.name == "mediparse.application.stage_refinement_run"
    ] == ["Doladění stupně: 4 pokusů, vítěz 0 (test/logreg), čas 4.000 s."]


def test_invalid_widened_config_reports_refinement_source() -> None:
    """Zúžení prostoru se odmítne celou hláškou se zdrojem konfigurace."""
    inputs = screening_inputs(min_df_high=1)
    services, _ = run_services()
    manifest = Mock()

    with pytest.raises(InvalidInputError) as error:
        StageRefinementRun(
            language=Language.EN,
            text_form=TextForm.DICTIONARY,
            inputs=Mock(read=Mock(return_value=inputs)),
            services=services,
            manifest=manifest,
        ).run()

    assert (
        str(error.value)
        == "Config doladění refinement: Meze min_df musí rozšířit původní prostor."
    )
    cast("Mock", services.environments.prepare).assert_not_called()
    manifest.write.assert_not_called()


def test_czech_refinement_scores_without_dictionary() -> None:
    """Předkolo drží anglické normalizace, scorer dostane české bez slovníku."""
    inputs = screening_inputs()
    services, workspace = run_services()
    corpus = cast("Mock", services.corpora.load).return_value
    table = corpus.table
    table.read_patients.side_effect = lambda subjects: tuple(
        replace(note, language=Language.CS)
        for note in notes()
        if note.subject_id in subjects
    )
    StageRefinementRun(
        language=Language.CS,
        text_form=TextForm.LEMMAS,
        inputs=Mock(read=Mock(return_value=inputs)),
        services=services,
        manifest=Mock(),
    ).run()
    assert workspace.scorer.call_args.args[2] == {"test": None, "r1": None}
    cast("Mock", services.corpora.load).assert_called_once_with(
        language=Language.CS, lemmatized=True, strip_diagnostic_sections=False
    )


def test_czech_refinement_refuses_english_notes() -> None:
    """České doladění odmítne anglickou tabulku bez zápisu manifestu."""
    inputs = screening_inputs()
    services, _ = run_services()
    manifest = Mock()
    with pytest.raises(InvalidInputError, match="požadovaný jazyk korpusu je cs"):
        StageRefinementRun(
            language=Language.CS,
            text_form=TextForm.LEMMAS,
            inputs=Mock(read=Mock(return_value=inputs)),
            services=services,
            manifest=manifest,
        ).run()
    manifest.write.assert_not_called()


@pytest.mark.parametrize(
    ("language", "text_form"),
    [
        (Language.EN, TextForm.ORIGINAL),
        (Language.CS, TextForm.ORIGINAL),
        (Language.CS, TextForm.LEMMAS),
        (Language.CS, TextForm.DICTIONARY),
    ],
)
def test_text_form_selects_corpus_and_normalization(
    language: Language, text_form: TextForm
) -> None:
    """Podoba vybírá korpus a přepisy; neplatná se odmítne před čtením."""
    inputs = Mock(read=Mock(return_value=screening_inputs()))
    services, workspace = run_services()
    cast("Mock", services.corpora.load).return_value.table.read_patients.side_effect = (
        lambda subjects: tuple(
            replace(note, language=language)
            for note in notes()
            if note.subject_id in subjects
        )
    )
    manifest = Mock()
    step = StageRefinementRun(
        language=language,
        text_form=text_form,
        inputs=inputs,
        services=services,
        manifest=manifest,
    )
    if text_form is TextForm.DICTIONARY:
        with pytest.raises(InvalidInputError, match="lemmas, original"):
            step.run()
        inputs.read.assert_not_called()
        manifest.write.assert_not_called()
        return
    step.run()
    cast("Mock", services.corpora.load).assert_called_once_with(
        language=language,
        lemmatized=text_form is TextForm.LEMMAS,
        strip_diagnostic_sections=False,
    )
    assert workspace.scorer.call_args.args[2] == {"test": None, "r1": None}
