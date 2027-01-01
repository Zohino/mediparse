"""Kontrola jazyka zpráv nezávislá na zdroji korpusu."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from mediparse.domain.inputs import InvalidInputError

if TYPE_CHECKING:
    from mediparse.application.ports.experiment import PatientNoteTable
    from mediparse.domain.identity import SubjectId
    from mediparse.domain.input_note import InputNote
    from mediparse.domain.language import Language


@dataclass(frozen=True)
class LanguageTable:
    """Tabulka, která odmítne zprávy v jiném než požadovaném jazyce."""

    table: PatientNoteTable
    language: Language

    def read(self) -> tuple[InputNote, ...]:
        """Přečte a ověří jazyk všech zpráv.

        Returns:
            Zprávy v původním pořadí.
        """
        return self._checked(self.table.read())

    def subjects(self) -> frozenset[SubjectId]:
        """Vrátí pacienty bez čtení textů.

        Returns:
            Všichni pacienti zdroje.
        """
        return self.table.subjects()

    def read_patients(self, subjects: frozenset[SubjectId]) -> tuple[InputNote, ...]:
        """Přečte a ověří zprávy vybraných pacientů.

        Returns:
            Vybrané zprávy v původním pořadí.
        """
        return self._checked(self.table.read_patients(subjects))

    def _checked(self, notes: tuple[InputNote, ...]) -> tuple[InputNote, ...]:
        for note in notes:
            if note.language is not self.language:
                # Identifikátor zprávy nese identifikátor pacienta a nesmí do hlášky.
                msg = f"Zpráva v jazyce {note.language}, požadovaný jazyk korpusu je {self.language}."
                raise InvalidInputError(msg)
        return notes
