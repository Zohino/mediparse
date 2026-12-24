"""Ruční orákula energie, ceny a průsečíků nákladů."""

from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from mediparse.domain.total_cost import (
    BreakEven,
    CostModel,
    EnergyCost,
    czk_per_avoided,
)
from mediparse.infrastructure.cost_model_file import load_cost_model
from mediparse.infrastructure.matrix_manifest import load_matrix
from mediparse.infrastructure.measurement_protocol_file import load_measurement_protocol
from tests.support import (
    REPOSITORY,
    REPOSITORY_COST_MODEL,
    REPOSITORY_MEASUREMENT_PROTOCOL,
)


@pytest.fixture
def model() -> CostModel:
    """Vrátí model s ručně zvoleným příkonem a cenou.

    Returns:
        Model s příkonem 7,2 W a cenou 7 Kč/kWh.
    """
    return CostModel(
        cpu_watts_per_core={"CPU": 7.2},
        electricity_czk_per_kwh=7.0,
        electricity_kg_co2_per_kwh=0.33,
        reference_row="smoketest",
        electricity_czk_per_kwh_min=3.6,
        electricity_czk_per_kwh_max=10.8,
    )


@pytest.mark.parametrize(
    ("cpu", "seconds", "gpu", "expected"),
    [
        ("CPU", 3600.0, 1.0, 1.0072),
        ("CPU", 3600.0, 0.0, 0.0072),
        ("unknown", 3600.0, 1.0, None),
        ("CPU", None, 1.0, None),
        ("CPU", 3600.0, None, None),
    ],
)
def test_training_energy(
    model: CostModel,
    cpu: str,
    seconds: float | None,
    gpu: float | None,
    expected: float | None,
) -> None:
    """CPU 25 920 J se přičte k energii GPU téhož foldu."""
    assert model.training_energy_kwh(cpu, seconds, gpu) == pytest.approx(expected)


@pytest.mark.parametrize(("joules", "expected"), [(10.0, 360000.0), (0.0, None)])
def test_operation_matches_training(joules: float, expected: float | None) -> None:
    """Jeden kWh vystačí na 360 tisíc zpráv po deseti joulech."""
    assert EnergyCost(1.0, joules).operation_matches_training_notes() == expected


@pytest.mark.parametrize(
    ("training", "inference", "state", "notes"),
    [
        (3.0, 6.0, BreakEven.ROW_PAYS_OFF, 1800000.0),
        (0.5, 12.0, BreakEven.REFERENCE_PAYS_OFF, 900000.0),
        (3.0, 12.0, BreakEven.REFERENCE_CHEAPER, None),
        (0.5, 6.0, BreakEven.ROW_CHEAPER, None),
        (1.0, 12.0, BreakEven.REFERENCE_CHEAPER, None),
        (1.0, 6.0, BreakEven.ROW_CHEAPER, None),
        (3.0, 10.0, BreakEven.REFERENCE_CHEAPER, None),
        (0.5, 10.0, BreakEven.ROW_CHEAPER, None),
        (1.0, 10.0, BreakEven.EQUAL, None),
        (1.5, 10.0, BreakEven.REFERENCE_CHEAPER, None),
        (1.0, 10.5, BreakEven.REFERENCE_CHEAPER, None),
    ],
)
def test_break_even(
    training: float,
    inference: float,
    state: BreakEven,
    notes: float | None,
) -> None:
    """Kombinace fixní a jednotkové ceny má ručně určený výsledek."""
    assert EnergyCost(training, inference).break_even(EnergyCost(1.0, 10.0)) == (
        state,
        notes,
    )


@given(*(st.floats(min_value=1e-3, max_value=1e3) for _ in range(4)))
def test_break_even_symmetry(t: float, i: float, dt: float, di: float) -> None:
    """V průsečíku se ceny rovnají a prohození obrací stav."""
    row, reference = EnergyCost(t + dt, i), EnergyCost(t, i + di)
    state, notes = row.break_even(reference)
    assert state == BreakEven.ROW_PAYS_OFF
    assert notes is not None
    assert row.training_kwh + notes * i / 3.6e6 == pytest.approx(
        t + notes * (i + di) / 3.6e6,
        rel=1e-6,
    )
    assert reference.break_even(row) == (BreakEven.REFERENCE_PAYS_OFF, notes)


@pytest.mark.parametrize(("energy", "expected"), [(1.52, 10.64), (None, None)])
def test_cost(model: CostModel, energy: float | None, expected: float | None) -> None:
    """Převod na koruny zachová nezměřenou hodnotu."""
    assert model.cost_czk(energy) == pytest.approx(expected)


@pytest.mark.parametrize(
    "change",
    [
        {"electricity_czk_per_kwh": 0.0},
        {"electricity_kg_co2_per_kwh": 0.0},
        {"electricity_czk_per_kwh": "7.0"},
        {"cpu_watts_per_core": {"CPU": 0.0}},
        {"foreign": 1},
        {"electricity_czk_per_kwh_min": 0.0},
        {"electricity_czk_per_kwh_max": 0.0},
        {"electricity_czk_per_kwh_min": 10.8, "electricity_czk_per_kwh_max": 3.6},
        {"electricity_czk_per_kwh_min": 7.1},
        {"electricity_czk_per_kwh_max": 6.9},
    ],
)
def test_invalid_config(model: CostModel, change: dict[str, object]) -> None:
    """Konfigurace odmítne nulové sazby, řetězec místo čísla a cizí pole."""
    with pytest.raises(ValidationError):
        CostModel.model_validate(model.model_dump() | change)


def test_repository_reference_exists() -> None:
    """Referenční řádek musí být součástí matice experimentu."""
    model = load_cost_model(REPOSITORY_COST_MODEL)
    assert model.reference_row in {
        row.id for row in load_matrix(REPOSITORY / "config/matrix.json").rows
    }


@pytest.mark.parametrize(
    ("energy", "expected"), [(1.0, (3.6, 10.8)), (None, (None, None))]
)
def test_cost_range(model: CostModel, energy: float | None, expected: tuple) -> None:
    """Rozsah ceny zachová chybějící měření."""
    assert model.cost_range_czk(energy) == expected


@pytest.mark.parametrize(
    ("extra", "avoided", "expected"),
    [
        (6, 2, 3),
        (0, 2, None),
        (-6, 2, None),
        (6, 0, None),
        (6, -2, None),
        (-6, -2, None),
    ],
)
def test_czk_per_avoided(extra: float, avoided: float, expected: float | None) -> None:
    """Poměr existuje jen při dražším provozu s méně neshodami."""
    assert czk_per_avoided(extra, avoided) == expected


@pytest.mark.parametrize(("cpu", "expected"), [("CPU", 28.8), ("unknown", None)])
def test_estimated_cpu_joules(
    model: CostModel, cpu: str, expected: float | None
) -> None:
    """Čtyři CPU-sekundy při 7,2 W znamenají 28,8 J, neznámý CPU nemá odhad."""
    assert model.estimated_cpu_joules(cpu, 4.0) == pytest.approx(expected)


def test_repository_reference_cpu_exists() -> None:
    """Wattmetr musí mít odhad pro referenční procesor protokolu měření."""
    assert (
        load_measurement_protocol(REPOSITORY_MEASUREMENT_PROTOCOL).reference_cpu
        in load_cost_model(REPOSITORY_COST_MODEL).cpu_watts_per_core
    )


@pytest.mark.parametrize(("energy", "expected"), [(1.52, 0.5016), (None, None)])
def test_co2(model: CostModel, energy: float | None, expected: float | None) -> None:
    """Přímé emise z celé energie odpovídají ručnímu převodu MPO."""
    assert model.co2_kg(energy) == pytest.approx(expected)
