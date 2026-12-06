"""Česká varianta vybrané kohorty smoketestu."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.language import Language

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    from mediparse.application.ports.corpus import NoteSink, NoteStream
    from mediparse.domain.input_note import InputNote


@dataclass(frozen=True)
class CzechCohort:
    """Přiřadí kohortě české texty bez změny výběru, identity a labelů."""

    source: NoteStream
    texts: Mapping[str, str]
    sink: NoteSink

    def run(self) -> None:
        """Zapíše české zprávy v pořadí vybrané kohorty."""
        self.sink.write(self._notes())

    def _notes(self) -> Iterator[InputNote]:
        for note in self.source.stream():
            try:
                text = self.texts[note.note_id]
            except KeyError:
                msg = "Česká syntetika neobsahuje protějšek každé zprávy kohorty."
                raise InvalidInputError(msg) from None
            yield replace(note, text=text, language=Language.CS)
