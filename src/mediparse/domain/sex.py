"""Pohlaví pacienta a jeho kód v tabulkách a preambuli."""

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
