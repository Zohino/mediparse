"""Čtení čítače Windows přes syntetický spustitelný soubor."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from mediparse.domain.inputs import InvalidInputError
from mediparse.infrastructure.windows_energy import WindowsPackageEnergy

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def powershell(tmp_path: Path) -> Path:
    """Vrátí cestu pro falešný PowerShell.

    Returns:
        Cesta spustitelného souboru v dočasném adresáři.
    """
    return tmp_path / "ps"


def _script(path: Path, body: str) -> None:
    path.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
    path.chmod(0o700)


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        ("1000000000000", 3600.0),
        ("32096065000", 115.545834),
        ("12\r\n", 12 * 3.6e-9),
        ("", None),
    ],
)
def test_energy_conversion(
    powershell: Path, output: str, expected: float | None
) -> None:
    """Pikowatthodiny se převedou definicí Wh; prázdný výstup nemá měření."""
    _script(powershell, f"printf '%s' '{output}'")
    assert WindowsPackageEnergy(powershell).read_joules() == pytest.approx(expected)


def test_missing_executable(powershell: Path) -> None:
    """Neexistující cesta znamená stroj bez čítače."""
    assert WindowsPackageEnergy(powershell).read_joules() is None


@pytest.mark.parametrize(
    ("body", "timeout", "match"),
    [
        ("exit 3", 60.0, "kód 3"),
        ("echo abc", 60.0, "Čítač RAPL nevrátil nezáporné celé číslo"),
        ("echo -5", 60.0, "Čítač RAPL nevrátil nezáporné celé číslo"),
        ("echo 1.5", 60.0, "Čítač RAPL nevrátil nezáporné celé číslo"),
        ("sleep 5", 0.1, "selhalo"),
    ],
)
def test_failed_measurement(
    powershell: Path, body: str, timeout: float, match: str
) -> None:
    """Chybný výstup, návratový kód i timeout jsou selháním měření."""
    _script(powershell, body)
    with pytest.raises(InvalidInputError, match=match):
        WindowsPackageEnergy(powershell, timeout_seconds=timeout).read_joules()


def test_unexecutable_file(powershell: Path) -> None:
    """Existující nespustitelný soubor nesmí předstírat chybějící čítač."""
    powershell.touch()
    with pytest.raises(InvalidInputError, match="Čtení čítače RAPL selhalo"):
        WindowsPackageEnergy(powershell).read_joules()


def test_query_arguments(powershell: Path, tmp_path: Path) -> None:
    """Dotaz používá nelokalizovanou třídu a instanci a ukončí se úspěšně."""
    arguments = tmp_path / "arguments"
    _script(powershell, f'printf "%s\\n" "$@" > "{arguments}"')
    assert WindowsPackageEnergy(powershell).read_joules() is None
    args = arguments.read_text(encoding="utf-8").splitlines()
    assert args[:3] == ["-NoProfile", "-NonInteractive", "-Command"]
    assert "Win32_PerfRawData_PowerMeterCounter_EnergyMeter" in args[3]
    assert "RAPL_Package0_PKG" in args[3]
    assert args[3].endswith("exit 0")
