"""Zdrojové texty překladu v adresáři souborů."""

from __future__ import annotations

import hashlib
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from mediparse.domain.inputs import InvalidInputError

if TYPE_CHECKING:
    from collections.abc import Iterable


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

    def has_entries(self) -> bool:
        """Zjistí, zda výstupní adresář existuje a obsahuje jakoukoli položku.

        Returns:
            Přítomnost alespoň jedné položky ve výstupním adresáři.
        """
        return self.directory.exists() and any(self.directory.iterdir())

    def write(self, notes: Iterable[tuple[str, str]]) -> int:
        """Zapíše zprávy v UTF-8 do samostatných textových souborů.

        Returns:
            Počet zapsaných zpráv.

        Raises:
            InvalidInputError: Výstupní adresář není prázdný.
        """
        self.directory.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(
            tempfile.mkdtemp(
                prefix=f".{self.directory.name}-", dir=self.directory.parent
            )
        )
        try:
            count = 0
            for note_id, text in notes:
                (staging / f"{note_id}.txt").write_text(text, encoding="utf-8")
                count += 1
            try:
                # Rename nahradí jen prázdný adresář, částečný export neleží v cíli.
                # Je to pojistka pro souběh, pravidlo hlídá use case.
                staging.replace(self.directory)
            except OSError:
                msg = "Výstupní adresář není prázdný."
                raise InvalidInputError(msg) from None
            return count
        finally:
            if staging.exists():
                shutil.rmtree(staging)
