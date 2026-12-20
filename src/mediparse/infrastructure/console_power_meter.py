"""Ruční odečty příkonu z konzole."""

import sys
import termios
from dataclasses import dataclass
from math import isfinite

from mediparse.domain.inputs import InvalidInputError


@dataclass(frozen=True)
class ConsolePowerMeter:
    """Wattmetr s desetinnou čárkou i tečkou a opakováním chybného vstupu."""

    @staticmethod
    def read(label: str) -> float:
        """Vyžádá kladný konečný odečet se zvukovým upozorněním.

        Returns:
            Příkon ve wattech.

        Raises:
            InvalidInputError: Vstup byl ukončen před odečtem.
        """
        while True:
            if sys.stdin.isatty():
                # Předčasně napsaná hodnota nepatří k okamžiku odečtu určenému nástrojem.
                termios.tcflush(sys.stdin, termios.TCIFLUSH)
            try:
                value = float(input(f"\a{label} — příkon [W]: ").replace(",", "."))
            except EOFError as error:
                msg = "Vstup wattmetru skončil před dokončením měření."
                raise InvalidInputError(msg) from error
            except ValueError:
                continue
            if isfinite(value) and value > 0:
                return value
