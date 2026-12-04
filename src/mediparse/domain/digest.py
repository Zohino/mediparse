"""Otisky: hexadecimální SHA-256, celý SHA-1 commitu a otisk sady souborů."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Final

from pydantic import AfterValidator, Field

if TYPE_CHECKING:
    from collections.abc import Iterable

Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
_COMMIT: Final = re.compile(r"[0-9a-f]{40}")


def commit_sha(value: str) -> str:
    """Ověří, že hodnota je celý SHA-1 hash commitu.

    Returns:
        Hodnota beze změny.

    Raises:
        ValueError: Hodnota není 40 hexadecimálních znaků, například zkrácený hash.
    """
    if _COMMIT.fullmatch(value) is None:
        msg = "Commit musí být celý SHA-1 hash (40 hexadecimálních znaků), například z `git rev-parse HEAD`."
        raise ValueError(msg)
    return value


CommitSha = Annotated[str, AfterValidator(commit_sha)]


def fingerprint(files: Iterable[tuple[str, bytes]]) -> str:
    """Otisk dvojic jméno a obsah: SHA-256 seznamu ve tvaru výstupu ``sha256sum`` seřazeného podle jména.

    Returns:
        Hexadecimální SHA-256 otisk.
    """
    return listing_sha256(
        (name, hashlib.sha256(content).hexdigest()) for name, content in files
    )


def listing_sha256(digests: Iterable[tuple[str, str]]) -> str:
    """Otisk seznamu hotových SHA-256 ve tvaru sha256sum seřazeného podle jména.

    Returns:
        Hexadecimální SHA-256 seznamu.
    """
    listing = "".join(f"{digest}  {name}\n" for name, digest in sorted(digests))
    return hashlib.sha256(listing.encode()).hexdigest()


@dataclass(frozen=True)
class Loaded[T]:
    """Načtená hodnota s otiskem a názvem zdroje."""

    value: T
    sha256: str
    source: str


def text_sha256(text: str) -> str:
    """Spočítá SHA-256 textu v UTF-8.

    Returns:
        Hexadecimální otisk původních bajtů textu.
    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
