"""Protokol měření latence a energie modelů."""

from __future__ import annotations

import json
import math

import pytest
from pydantic import ValidationError

from mediparse.domain.environment import GpuDevice, Hardware
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.measurement_protocol import MeasurementProtocol
from mediparse.infrastructure.measurement_protocol_file import load_measurement_protocol
from tests.support import REPOSITORY_MEASUREMENT_PROTOCOL


@pytest.fixture
def protocol() -> MeasurementProtocol:
    """Načte protokol měření přímo z configu repozitáře.

    Returns:
        Validovaný protokol používaný akceptačními příklady.
    """
    return load_measurement_protocol(REPOSITORY_MEASUREMENT_PROTOCOL)


def test_repository_config_matches_protocol(protocol: MeasurementProtocol) -> None:
    """Soubor obsahuje přesně hodnoty schválené před evaluací."""
    assert protocol.model_dump() == {
        "max_threads": 6,
        "latency": {"warmup": 10, "samples": 1000, "seed": 0},
        "reference_cpu": "Intel(R) Core(TM) Ultra 9 185H",
        "reference_gpu": "NVIDIA GeForce RTX 4050 Laptop GPU",
    }


def test_protocol_is_frozen(protocol: MeasurementProtocol) -> None:
    """Protokol měření nelze po načtení měnit."""
    with pytest.raises(ValidationError):
        protocol.max_threads = 8  # ty: ignore[invalid-assignment]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("max_threads", 0),
        ("unknown", 0),
        ("reference_cpu", ""),
        ("reference_gpu", ""),
        ("latency", {"warmup": 10, "samples": 0}),
        ("max_threads", "6"),
    ],
)
def test_invalid_config_is_rejected(
    protocol: MeasurementProtocol, field: str, value: object
) -> None:
    """Config odmítne neplatné meze, neznámé pole i převod řetězce na číslo."""
    with pytest.raises(ValidationError):
        MeasurementProtocol.model_validate_json(
            json.dumps(protocol.model_dump() | {field: value})
        )


@pytest.mark.parametrize(
    ("package_joules", "gpu_joules", "expected"),
    [(300.0, 50.0, 350.0), (0.0, 0.0, 0.0)],
)
def test_inference_energy_joules(
    protocol: MeasurementProtocol,
    package_joules: float,
    gpu_joules: float,
    expected: float,
) -> None:
    """Energie pouzdra CPU a NVML dávají ručně spočtený součet."""
    assert protocol.inference_energy_joules(package_joules, gpu_joules) == expected


@pytest.mark.parametrize(
    ("package_joules", "gpu_joules"),
    [(-1.0, 0.0), (math.inf, 0.0), (0.0, -1.0), (0.0, math.nan)],
)
def test_inference_energy_rejects_invalid_inputs(
    protocol: MeasurementProtocol, package_joules: float, gpu_joules: float
) -> None:
    """Energie inference odmítá záporné a nekonečné vstupy i NaN."""
    with pytest.raises(InvalidInputError, match="konečná a nezáporná"):
        protocol.inference_energy_joules(package_joules, gpu_joules)


@pytest.mark.parametrize(
    ("cpu", "gpus", "expected"),
    [
        (
            "Intel(R) Core(TM) Ultra 9 185H",
            ("NVIDIA GeForce RTX 4050 Laptop GPU",),
            True,
        ),
        ("Other CPU", ("NVIDIA GeForce RTX 4050 Laptop GPU",), False),
        ("Intel(R) Core(TM) Ultra 9 185H", (), False),
        (
            "Intel(R) Core(TM) Ultra 9 185H",
            ("NVIDIA GeForce RTX 4050 Laptop GPU", "Other GPU"),
            False,
        ),
    ],
)
def test_is_reference_machine(
    protocol: MeasurementProtocol, cpu: str, gpus: tuple[str, ...], *, expected: bool
) -> None:
    """Referenční notebook má přesně jedno viditelné referenční GPU."""
    hardware = Hardware(
        cpu_model=cpu,
        logical_cores=22,
        available_cores=22,
        memory_bytes=1024,
        gpus=tuple(GpuDevice(name=name, memory_total_bytes=1024) for name in gpus),
    )
    assert protocol.is_reference_machine(hardware) is expected


def test_max_threads_is_required(protocol: MeasurementProtocol) -> None:
    """Bez stropu vláken není protokol měření úplný."""
    with pytest.raises(ValidationError, match="max_threads"):
        MeasurementProtocol.model_validate(protocol.model_dump(exclude={"max_threads"}))
