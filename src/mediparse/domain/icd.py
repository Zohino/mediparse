"""Kód ICD obou verzí a přiřazení kódu k diagnóze pětice podle předpon."""

from __future__ import annotations

import re
from collections.abc import Mapping
from enum import IntEnum
from itertools import combinations
from typing import TYPE_CHECKING, Final, Self

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from mediparse.domain.diagnosis import Diagnosis, PerDiagnosis

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

type RawCode = tuple[str | None, str | None]
type IcdPrefixes = Mapping[IcdVersion, tuple[str, ...]]

_CODE: Final = re.compile(r"^[0-9A-Z]+$")


class IcdVersion(IntEnum):
    """Verze klasifikace, ve které je kód zapsaný."""

    NINE = 9
    TEN = 10


def _normalized(code: str) -> str:
    normalized = code.strip().upper()
    if not _CODE.fullmatch(normalized):
        msg = f"Kód ICD smí obsahovat jen číslice a písmena bez teček: {code!r}."
        raise ValueError(msg)
    return normalized


class IcdCode(BaseModel):
    """Kód ICD bez teček, jak ho zapisuje MIMIC i GEMs."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    version: IcdVersion
    code: str

    @field_validator("code")
    @classmethod
    def _valid_code(cls, code: str) -> str:
        return _normalized(code)


class DiagnosisCodes(BaseModel):
    """Předpony kódů každé diagnózy podle verze; kód nepatří do dvou diagnóz."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    prefixes: PerDiagnosis[Mapping[IcdVersion, tuple[str, ...]]]

    @model_validator(mode="after")
    def _valid_prefixes(self) -> Self:
        validate_prefixes(self.prefixes)
        return self

    def representative(self, diagnosis: Diagnosis, version: IcdVersion) -> str | None:
        """Vybere reprezentativní kód diagnózy ve zvolené verzi.

        Returns:
            První předpona z configu, nebo None pro verzi bez předpon.
        """
        prefixes = self.prefixes[diagnosis].get(version, ())
        return prefixes[0] if prefixes else None

    def diagnosis_of(self, code: IcdCode) -> Diagnosis | None:
        """Najde diagnózu, jejíž předpona v téže verzi začíná kód.

        Returns:
            Diagnóza nebo None, když kód nepatří do žádné skupiny.
        """
        return prefix_key(self.prefixes, code)


def validate_prefixes[K](prefixes: Mapping[K, IcdPrefixes]) -> None:
    """Ověří neprázdné, normalizované a navzájem oddělené předpony.

    Raises:
        ValueError: Předpony jsou prázdné, nenormalizované nebo se překrývají.
    """
    for key, by_version in prefixes.items():
        if not any(by_version.values()):
            msg = f"Entita {key} nemá žádnou předponu."
            raise ValueError(msg)
        for prefix in (p for ps in by_version.values() for p in ps):
            if not _CODE.fullmatch(prefix):
                msg = f"Předpona {prefix!r} entity {key} není normalizovaná (velká písmena, bez mezer a teček)."
                raise ValueError(msg)
    for version in IcdVersion:
        owned = [
            (key, p)
            for key, versions in prefixes.items()
            for p in versions.get(version, ())
        ]
        for (first, a), (second, b) in combinations(owned, 2):
            if first != second and (a.startswith(b) or b.startswith(a)):
                msg = f"Předpony {a} ({first}) a {b} ({second}) se v ICD-{version.value} překrývají."
                raise ValueError(msg)


def prefix_key[K](prefixes: Mapping[K, IcdPrefixes], code: IcdCode) -> K | None:
    """Najde vlastníka předpony kódu ve stejné verzi.

    Returns:
        Klíč entity nebo None.
    """
    return next(
        (
            key
            for key, versions in prefixes.items()
            if code.code.startswith(versions.get(code.version, ()))
        ),
        None,
    )


class EntityPrefixes(BaseModel):
    """Předpony libovolných entit podle verze ICD."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    prefixes: Mapping[str, IcdPrefixes]

    @model_validator(mode="after")
    def _valid(self) -> Self:
        validate_prefixes(self.prefixes)
        return self

    def key_of(self, code: IcdCode) -> str | None:
        """Najde entitu podle předpony.

        Returns:
            Klíč entity nebo None.
        """
        return prefix_key(self.prefixes, code)


def parse_raw_code(raw: RawCode) -> IcdCode | None:
    """Převede surovou dvojici verze a kódu.

    Returns:
        Platný kód nebo None pro neplatnou dvojici.
    """
    version, code = raw
    if version is None or code is None:
        return None
    try:
        return IcdCode(version=IcdVersion(int(version)), code=code)
    except ValueError:
        return None


def assign_codes[T](
    raw: Iterable[RawCode], assign: Callable[[IcdCode], T]
) -> tuple[dict[RawCode, T], int]:
    """Přiřadí hodnoty platným odlišným dvojicím a spočítá neplatné.

    Returns:
        Přiřazení surovým dvojicím a počet odlišných neplatných dvojic.
    """
    assigned = {}
    invalid = 0
    for pair in set(raw):
        code = parse_raw_code(pair)
        if code is None:
            invalid += 1
        else:
            assigned[pair] = assign(code)
    return assigned, invalid
