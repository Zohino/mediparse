"""Pohlaví pacienta a jeho kód v tabulkách a preambuli."""

from __future__ import annotations

from enum import StrEnum


class Sex(StrEnum):
    """Pohlaví pacienta, které se ve zprávě projeví polem Sex a zájmeny."""

    FEMALE = "female"
    MALE = "male"

    @property
    def code(self) -> str:
        """Hodnota pole Sex v preambuli.

        Returns:
            ``F`` nebo ``M``.
        """
        return "F" if self is Sex.FEMALE else "M"

    @classmethod
    def of_code(cls, code: str) -> Sex | None:
        """Převede přesný kód pole Sex na pohlaví.

        Returns:
            Pohlaví pro F nebo M, jinak None.
        """
        return next((sex for sex in cls if sex.code == code), None)
