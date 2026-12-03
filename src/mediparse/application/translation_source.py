"""Export zdroje překladu pouze do prázdného cíle."""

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

    def has_entries(self) -> bool:
        """Zjistí, zda výstupní adresář existuje a obsahuje jakoukoli položku."""

    def write(self, notes: Iterable[tuple[str, str]]) -> int:
        """Zapíše texty a vrátí jejich počet."""


@dataclass(frozen=True)
class TranslationSourceExport:
    """Vyexportuje zdroj překladu pouze do prázdného adresáře."""

    notes: NoteTexts
    export: NoteTextExport

    def run(self) -> int:
        """Odmítne přepsání a zapíše všechny dávky zdroje.

        Returns:
            Počet zapsaných zpráv.

        Raises:
            InvalidInputError: Výstupní adresář není prázdný.
        """
        if self.export.has_entries():
            msg = "Výstupní adresář není prázdný."
            raise InvalidInputError(msg)
        count = self.export.write(itertools.chain.from_iterable(self.notes.batches()))
        logger.info("Zapsáno %d zpráv.", count)
        return count
