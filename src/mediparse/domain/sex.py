"""Pohlaví pacienta a jeho kód v tabulkách a preambuli."""

from __future__ import annotations

from enum import StrEnum


class Sex(StrEnum):
    """Pohlaví pacienta, které se ve zprávě projeví polem Sex a zájmeny."""

    FEMALE = "female"
    MALE = "male"

    @property
    def code(self) -> str:
        """Kód F nebo M pro pole Sex preambule i sloupec patients.gender.

        Returns:
            ``F`` nebo ``M``.
        """
        return "F" if self is Sex.FEMALE else "M"

    @classmethod
    def of_code(cls, code: str) -> Sex | None:
        """Převede přesný kód F nebo M z pole Sex preambule či patients.gender.

        Returns:
            Pohlaví pro F nebo M, jinak None.
        """
        return next((sex for sex in cls if sex.code == code), None)
