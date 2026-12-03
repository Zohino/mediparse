"""Export zdroje překladu bez přepsání existujících textů."""

from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from mediparse.domain.inputs import InvalidInputError

if TYPE_CHECKING:
    from collections.abc import Iterable

    from mediparse.application.ports.corpus import NoteTexts

logger = logging.getLogger(__name__)


class NoteTextExport(Protocol):
    """Výstup samostatných textů zpráv."""

    def has_texts(self) -> bool:
        """Zjistí přítomnost existujících textů."""

    def write(self, notes: Iterable[tuple[str, str]]) -> int:
        """Zapíše texty a vrátí jejich počet."""


@dataclass(frozen=True)
class TranslationSourceExport:
    """Vyexportuje zdroj překladu pouze do adresáře bez textů."""

    notes: NoteTexts
    export: NoteTextExport

    def run(self) -> int:
        """Odmítne přepsání a zapíše všechny dávky zdroje.

        Returns:
            Počet zapsaných zpráv.

        Raises:
            InvalidInputError: Výstup už obsahuje textové soubory.
        """
        if self.export.has_texts():
            msg = "Výstupní adresář už obsahuje textové soubory."
            raise InvalidInputError(msg)
        count = self.export.write(itertools.chain.from_iterable(self.notes.batches()))
        logger.info("Zapsáno %d zpráv.", count)
        return count
