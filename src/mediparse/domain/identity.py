"""Identita pacienta, řádku matice a stupně jako omezená primitiva domény."""

from __future__ import annotations

from typing import Annotated

from pydantic import Field, TypeAdapter, ValidationError

from mediparse.domain.inputs import InvalidInputError

# Omezení validuje jen pydantic model; na dataclassech je anotace dokumentací pojmu.
SubjectId = Annotated[int, Field(gt=0)]
Fold = Annotated[int, Field(ge=0)]
ValidationParts = Annotated[int, Field(ge=2)]
RowId = Annotated[str, Field(pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$")]

StageName = Annotated[str, Field(pattern=r"^[a-z0-9_]+$")]


_STAGE_NAME = TypeAdapter(StageName)


def ensure_stage_name(stage: str) -> str:
    """Ověří jméno pro konvenční cesty stupně.

    Returns:
        Validované jméno stupně.

    Raises:
        InvalidInputError: Jméno není malými písmeny, číslicemi a podtržítky.
    """
    try:
        return _STAGE_NAME.validate_python(stage)
    except ValidationError as error:
        msg = f"Neplatné jméno stupně: {stage}"
        raise InvalidInputError(msg) from error
