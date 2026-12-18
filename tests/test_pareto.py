"""Agregace foldů, diagnóz a strojů podle nezávislých očekávání."""

from dataclasses import replace

import pytest

from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.environment import GpuDevice
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.measurement import describe_machines
from mediparse.domain.pareto import fold_median, macro_f1
from tests.manifest_support import METRIC_ROWS, training_manifest


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([0.5, 0.1, 0.3, 0.2, 0.4], 0.3),
        ([1.0, 2.0, 3.0, 4.0], 2.5),
        ([1.0, None, 3.0], None),
    ],
)
def test_fold_median(values: list[float | None], expected: float | None) -> None:
    """Medián nesmí vynechat nezměřený fold."""
    assert fold_median(values) == expected


def test_empty_median_is_refused() -> None:
    """Bez foldů neexistuje medián."""
    with pytest.raises(InvalidInputError, match="Medián vyžaduje alespoň jeden fold"):
        fold_median([])


def test_macro_f1_requires_each_diagnosis_once() -> None:
    """Průměr pěti F1 je 0,8; neúplná či opakovaná diagnóza se odmítne."""
    metrics = tuple(
        replace(
            METRIC_ROWS[0], diagnosis=d, decision=replace(METRIC_ROWS[0].decision, f1=f)
        )
        for d, f in zip(Diagnosis, [0.8, 0.9, 0.7, 0.6, 1.0], strict=True)
    )
    assert macro_f1(metrics) == pytest.approx(0.8)
    for invalid in (metrics[:4], (*metrics[:4], metrics[0])):
        with pytest.raises(
            InvalidInputError,
            match="Macro-F1 vyžaduje každou z pěti diagnóz právě jednou",
        ):
            macro_f1(invalid)


@pytest.mark.parametrize(
    ("machines", "expected"),
    [
        (
            [("B", ("NVIDIA A40",) * 4), ("A", ("RTX",)), ("B", ("NVIDIA A40",) * 4)],
            "A, 1\u00d7 RTX; B, 4\u00d7 NVIDIA A40",
        ),
        ([("C", ("Y", "X", "Y"))], "C, 1\u00d7 X, 2\u00d7 Y"),
        ([("D", ())], "D"),
        ([("C", ("X", "Y", "X"))], "C, 2\u00d7 X, 1\u00d7 Y"),
    ],
)
def test_describe_machines(
    machines: list[tuple[str, tuple[str, ...]]], expected: str
) -> None:
    """Popis zachová párování CPU a GPU, setřídí stroje a sloučí opakování."""
    hardware = []
    for cpu, gpus in machines:
        hardware.append(
            training_manifest().hardware.model_copy(
                update={
                    "cpu_model": cpu,
                    "gpus": tuple(
                        GpuDevice(name=name, memory_total_bytes=1000) for name in gpus
                    ),
                }
            )
        )
    assert describe_machines(hardware) == expected
