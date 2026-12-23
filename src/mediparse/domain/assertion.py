"""Pravidla a stavy asertace zmínek podle ConText."""

from __future__ import annotations

import re
from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, model_validator

from mediparse.domain.extraction_entity import normalized_name
from mediparse.domain.extraction_scope import NonemptyString


class AssertionStatus(StrEnum):
    """Stav zmínky s prioritou při souběhu více signálů."""

    # Pořadí rozhoduje souběh: negace popírá nemoc i v rodinné anamnéze.
    NEGATED = "negated"
    FAMILY_HISTORY = "family_history"
    HYPOTHETICAL = "hypothetical"
    UNCERTAIN = "uncertain"
    AFFIRMED = "affirmed"


class Cues(BaseModel):
    """Signální fráze působící před zmínkou nebo za ní."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    before: tuple[NonemptyString, ...]
    after: tuple[NonemptyString, ...]


class AssertionRules(BaseModel):
    """Pravidla ConText (Harkema 2009), z medspaCy context_rules.json (MIT)."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    cues: dict[AssertionStatus, Cues]
    negated_prefixes: tuple[NonemptyString, ...]
    negated_suffixes: tuple[NonemptyString, ...]
    negated_answers: tuple[NonemptyString, ...]
    pseudo: tuple[NonemptyString, ...]
    terminations: tuple[NonemptyString, ...]
    family_sections: tuple[NonemptyString, ...]

    @model_validator(mode="after")
    def _distinct_normalized_roles(self) -> Self:
        if AssertionStatus.AFFIRMED in self.cues:
            msg = "Tvrzený stav nesmí mít signální fráze."
            raise ValueError(msg)
        roles = {
            status.value: (*cues.before, *cues.after)
            for status, cues in self.cues.items()
        } | {"pseudo": self.pseudo, "terminations": self.terminations}
        owners: dict[str, str] = {}
        for role, phrases in roles.items():
            for phrase in phrases:
                if phrase != normalized_name(phrase) or not re.fullmatch(
                    r"[A-Za-z0-9](?:.*[A-Za-z0-9])?", phrase
                ):
                    msg = f"Fráze {phrase!r} musí být normalizovaná a ohraničená písmeny či číslicemi."
                    raise ValueError(msg)
                if phrase in owners and owners[phrase] != role:
                    msg = f"Fráze {phrase!r} má více rolí."
                    raise ValueError(msg)
                owners[phrase] = role
        return self
