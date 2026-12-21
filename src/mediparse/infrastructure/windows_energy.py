"""Kumulativní energie pouzdra RAPL z Windows Energy Meter ve WSL."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from mediparse.domain.inputs import InvalidInputError

# PowerShell není na referenčním WSL v PATH; cesta odpovídá výchozímu automountu.
POWERSHELL: Final = Path(
    "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"
)
# Chybějící třída má bez exit 0 návratový kód 1 místo prázdného měření.
QUERY: Final = (
    "Get-CimInstance -ClassName Win32_PerfRawData_PowerMeterCounter_EnergyMeter "
    "-Filter \"Name='RAPL_Package0_PKG'\" -ErrorAction SilentlyContinue "
    "| ForEach-Object Energy; exit 0"
)
# WMI vrací pWh: 1e-12 Wh * 3600 J/Wh.
JOULES_PER_PICOWATT_HOUR: Final = 3.6e-9


@dataclass(frozen=True)
class WindowsPackageEnergy:
    """Čtení pouzdra CPU přes nelokalizovanou WMI třídu a instanci."""

    powershell: Path = POWERSHELL
    timeout_seconds: float = 60.0

    def read_joules(self) -> float | None:
        """Přečte kumulativní energii pouzdra v joulech.

        Returns:
            Energie v J, bez PowerShellu nebo čítače None.

        Raises:
            InvalidInputError: Spuštění či výstup existujícího PowerShellu selhal.
        """
        if not self.powershell.is_file():
            return None
        try:
            done = subprocess.run(
                [
                    str(self.powershell),
                    "-NoProfile",
                    "-NonInteractive",
                    "-Command",
                    QUERY,
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                # Stderr PowerShellu v cs-CZ používá OEM kódovou stránku.
                errors="replace",
                check=False,
                timeout=self.timeout_seconds,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            msg = f"Čtení čítače RAPL selhalo: {error}"
            raise InvalidInputError(msg) from error
        if done.returncode:
            msg = f"Čtení čítače RAPL selhalo (kód {done.returncode}): {done.stderr.strip()}"
            raise InvalidInputError(msg)
        energy = done.stdout.strip()
        if not energy:
            return None
        if not energy.isascii() or not energy.isdecimal():
            msg = "Čítač RAPL nevrátil nezáporné celé číslo."
            raise InvalidInputError(msg)
        return int(energy) * JOULES_PER_PICOWATT_HOUR
