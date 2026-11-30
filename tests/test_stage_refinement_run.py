"""Provenance a úplný souhrn doladění přes paměťové porty."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import Mock

from mediparse.application.stage_refinement_run import StageRefinementRun
from mediparse.application.stage_tuning_run import StageTuningRun
from mediparse.domain.digest import Loaded
from mediparse.domain.stage_refinement import RefinementConfig, RefinementInputs
from mediparse.infrastructure.matrix_manifest import load_matrix
from tests.stage_run_support import (
    assert_run_provenance,
    encoder_stage_config,
    run_services,
)
from tests.support import REPOSITORY_MATRIX

if TYPE_CHECKING:
    import pytest

    from mediparse.domain.run_manifest import (
        StageRefinementManifest,
        StageTuningManifest,
    )


def screening_inputs() -> RefinementInputs:
    """Připraví předkolo na paměťových portech se specifikací encoderu.

    Returns:
        Vstupy doladění s konzistentní návazností a rozpočtem tří pokusů.
    """
    services, workspace = run_services()
    manifests: list[StageTuningManifest] = []
    stage = Loaded(encoder_stage_config(), "b" * 64, "stage")
    StageTuningRun(
        inputs=Mock(read=Mock(return_value=stage)),
        services=services,
        manifest=Mock(write=manifests.append),
    ).run()
    matrix = load_matrix(REPOSITORY_MATRIX)
    matrix = matrix.model_copy(
        update={
            "rows": tuple(
                row.model_copy(update={"tuning_trials": 3}) for row in matrix.rows
            )
        }
    )
    return RefinementInputs(
        stage=stage,
        refinement=Loaded(
            RefinementConfig(random_startup_trials=1, widened={}),
            "c" * 64,
            "refinement",
        ),
        matrix=Loaded(matrix, "f" * 64, "matrix"),
        screening=Loaded(
            tuple(workspace.progress.return_value.records), "d" * 64, "screening"
        ),
        screening_manifest=Loaded(manifests[0], "a" * 64, "screening manifest"),
    )


def test_refinement_preserves_port_values_and_logs_summary(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Doladění zachová encoder, předané prostředí, normalizace a výstupní otisky."""
    inputs = screening_inputs()
    caplog.set_level("INFO", logger="mediparse.application.stage_refinement_run")
    services, workspace = run_services()
    manifests: list[StageRefinementManifest] = []
    StageRefinementRun(
        inputs=Mock(read=Mock(return_value=inputs)),
        services=services,
        manifest=Mock(write=manifests.append),
    ).run()
    (manifest,) = manifests
    assert_run_provenance(manifest, workspace)
    assert [
        record.getMessage()
        for record in caplog.records
        if record.name == "mediparse.application.stage_refinement_run"
    ] == ["Doladění stupně: 4 pokusů, vítěz 0 (test/logreg), čas 4.000 s."]
