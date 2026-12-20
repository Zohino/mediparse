"""Ruční orákula kontroly odhadu energie wattmetrem."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from pydantic import ValidationError

from mediparse.domain.wall_power import (
    POWER_PLAN,
    NetPower,
    PowerWindow,
    WallPower,
    deviation_ratio,
    net_power,
)
from mediparse.infrastructure.decision_rule_file import load_decision_rule
from tests.manifest_support import training_manifest
from tests.support import REPOSITORY_DECISION_RULE

if TYPE_CHECKING:
    from mediparse.domain.representation import Device

BEFORE = PowerWindow(seconds=10.0, cpu_seconds=1.0, gpu_joules=20.0, watts=(30.0, 32.0))
AFTER = PowerWindow(seconds=20.0, cpu_seconds=4.0, gpu_joules=80.0, watts=(34.0, 36.0))
LOAD = PowerWindow(seconds=10.0, cpu_seconds=15.0, gpu_joules=330.0, watts=(90.0, 96.0))


@pytest.mark.parametrize(("device", "expected"), [("cuda", 33.0), ("cpu", 3.0)])
def test_manual_net_power(device: Device, expected: float) -> None:
    """Nestejně dlouhé klidy dávají 60 W ze zásuvky a 33 či 3 W odhadem."""
    rule = load_decision_rule(REPOSITORY_DECISION_RULE).model_copy(
        update={"cpu_watts_per_core": 2.0}
    )
    assert net_power(BEFORE, LOAD, AFTER, device=device, rule=rule) == NetPower(
        wall_watts=60.0, estimated_watts=expected
    )


def test_ratio_of_means() -> None:
    """Poměr průměrů je 1,5, nikoliv průměr poměrů."""
    assert deviation_ratio((
        NetPower(wall_watts=60.0, estimated_watts=33.0),
        NetPower(wall_watts=30.0, estimated_watts=27.0),
    )) == pytest.approx(1.5)


@pytest.mark.parametrize(("idles", "loads", "nets"), [(1, 1, 1), (2, 1, 0), (2, 1, 2)])
def test_rejects_inconsistent_counts(idles: int, loads: int, nets: int) -> None:
    """Výstup odmítne neúplná sousední okna i chybějící přírůstky."""
    training = training_manifest()
    with pytest.raises(ValidationError, match="Klidů"):
        WallPower(
            row_id="row",
            fold=0,
            device="cpu",
            threads=6,
            plan=POWER_PLAN,
            cpu_watts_per_core=2.0,
            idle=(BEFORE,) * idles,
            load=(LOAD,) * loads,
            net=(NetPower(wall_watts=60.0, estimated_watts=3.0),) * nets,
            deviation_ratio=20.0,
            hardware=training.hardware,
            environment=training.environment,
            training_manifest_sha256="a" * 64,
            model_files_sha256="b" * 64,
            predictions_sha256="c" * 64,
            dataset_sha256="d" * 64,
            lemmas_sha256=None,
            decision_rule_sha256="e" * 64,
        )
