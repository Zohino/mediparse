"""Souvislé díly tabulky pro bezstavové zpracování kohorty."""

from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from mediparse.domain.inputs import InvalidInputError


class Shard(BaseModel):
    """Pořadové číslo dílu v úplném rozkladu tabulky."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    index: Annotated[int, Field(ge=1)]
    count: Annotated[int, Field(ge=1)]

    @model_validator(mode="after")
    def _index_within_count(self) -> Self:
        if self.index > self.count:
            msg = "Index dílu nesmí překročit počet dílů."
            raise ValueError(msg)
        return self

    def rows(self, total: int) -> range:
        """Vrátí souvislý úsek řádků příslušný tomuto dílu.

        Returns:
            Indexy řádků ve vstupní tabulce.
        """
        return range(
            (self.index - 1) * total // self.count, self.index * total // self.count
        )


def ensure_complete(notes: int, cohort: int) -> None:
    """Ověří, že složené díly pokrývají neprázdnou kohortu.

    Raises:
        InvalidInputError: Počet zpráv neodpovídá neprázdné kohortě.
    """
    if notes < 1 or notes != cohort:
        msg = "Počet zpráv složených dílů neodpovídá neprázdné kohortě."
        raise InvalidInputError(msg)
