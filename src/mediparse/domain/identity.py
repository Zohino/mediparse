"""Identita pacienta a řádku matice jako omezená primitiva domény."""

from __future__ import annotations

import re
from typing import Annotated

from pydantic import Field

from mediparse.domain.inputs import InvalidInputError

# Omezení validuje jen pydantic model; na dataclassech je anotace dokumentací pojmu.
SubjectId = Annotated[int, Field(gt=0)]
RowId = Annotated[str, Field(pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$")]

StageName = Annotated[str, Field(pattern=r"^[a-z0-9_]+$")]


def ensure_stage_name(stage: str) -> None:
    """Ověří jméno pro konvenční cesty stupně.

    Raises:
        InvalidInputError: Jméno není malými písmeny, číslicemi a podtržítky.
    """
    if re.fullmatch(r"[a-z0-9_]+", stage) is None:
        msg = f"Neplatné jméno stupně: {stage}"
        raise InvalidInputError(msg)
