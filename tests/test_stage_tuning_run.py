"""Provenance a úplný souhrn ladění přes paměťové porty."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import Mock

from mediparse.application.stage_tuning_run import StageTuningRun
from mediparse.domain.digest import Loaded
from tests.stage_run_support import (
    assert_run_provenance,
    encoder_stage_config,
    run_services,
)

if TYPE_CHECKING:
    import pytest

    from mediparse.domain.run_manifest import StageTuningManifest


def test_tuning_preserves_port_values_and_logs_summary(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Encoder, pracovní prostředí i pozorovaný hardware projdou do manifestu."""
    caplog.set_level("INFO", logger="mediparse.application.stage_tuning_run")
    services, workspace = run_services()
    manifests: list[StageTuningManifest] = []
    StageTuningRun(
        inputs=Mock(
            read=Mock(return_value=Loaded(encoder_stage_config(), "b" * 64, "stage"))
        ),
        services=services,
        manifest=Mock(write=manifests.append),
    ).run()
    (manifest,) = manifests
    assert_run_provenance(manifest, workspace)
    assert [
        record.getMessage()
        for record in caplog.records
        if record.name == "mediparse.application.stage_tuning_run"
    ] == ["Ladění stupně: 5 pokusů, vítěz 0 (test/logreg), čas 5.000 s."]
