"""Zdrojové texty překladu v adresáři souborů."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mediparse.domain.inputs import InvalidInputError

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path


@dataclass(frozen=True)
class NoteTextDirectory:
    """Adresář zdrojových textů překladu, soubor `<note_id>.txt` na zprávu."""

    directory: Path

    def read(self, note_id: str, sha256: str) -> str:
        """Přečte neprázdný zdroj v UTF-8 a ověří otisk jeho původních bajtů.

        Returns:
            Text zdrojové zprávy.

        Raises:
            InvalidInputError: Zdroj nelze přečíst, je prázdný nebo má jiný otisk.
        """
        try:
            raw = (self.directory / f"{note_id}.txt").read_bytes()
            text = raw.decode("utf-8")
        except (OSError, UnicodeDecodeError):
            msg = "Zdrojovou zprávu nelze přečíst."
            raise InvalidInputError(msg) from None
        if hashlib.sha256(raw).hexdigest() != sha256 or not text.strip():
            msg = "Zdrojová zpráva je prázdná nebo má jiný otisk."
            raise InvalidInputError(msg)
        return text

    def has_texts(self) -> bool:
        """Zjistí, zda adresář obsahuje texty.

        Returns:
            Přítomnost alespoň jednoho souboru s příponou txt.
        """
        return any(self.directory.glob("*.txt"))

    def write(self, notes: Iterable[tuple[str, str]]) -> int:
        """Zapíše zprávy v UTF-8 do samostatných textových souborů.

        Returns:
            Počet zapsaných zpráv.
        """
        self.directory.mkdir(parents=True, exist_ok=True)
        count = 0
        for note_id, text in notes:
            (self.directory / f"{note_id}.txt").write_text(text, encoding="utf-8")
            count += 1
        return count
