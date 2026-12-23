"""Načtení ověřených anotací MIMIC-III-Ext-Notes bez úniku obsahu do chyb."""

from __future__ import annotations

import csv
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict

from mediparse.domain.assertion_evaluation import (
    AnnotatedCorpus,
    AnnotatedNote,
    ExtNoteId,
    NegationLabel,
    merged_label,
)
from mediparse.domain.bootstrap import BootstrapPlan
from mediparse.domain.identity import SubjectId
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.mention_span import MentionSpan
from mediparse.domain.seed import Seed
from mediparse.infrastructure.file_digest import file_sha256
from mediparse.infrastructure.input_file import parse_config_file
from mediparse.infrastructure.mimic_tables import MimicTable

if TYPE_CHECKING:
    from collections.abc import Generator

EXT_NOTES_PATH = Path("config/ext_notes.json")


class ExtNotesConfig(BaseModel):
    """Otisky a adresy externí sady, seed dělení a plán bootstrapu."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    bootstrap: BootstrapPlan
    seed: Seed
    notes: MimicTable
    labels: MimicTable


def load_ext_notes_config(path: Path) -> ExtNotesConfig:
    """Načte vědeckou konfiguraci externí sady.

    Returns:
        Validovaný config.
    """
    return parse_config_file(path, ExtNotesConfig.model_validate_json)


class _NoteRow(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    row_id: ExtNoteId
    subject_id: SubjectId
    text: str


class _LabelRow(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    row_id: ExtNoteId
    trigger_word: str
    start: int
    end: int
    negation: NegationLabel


@contextmanager
def _csv_rows(path: Path) -> Generator[csv.DictReader[str]]:
    try:
        # Překlad konců řádků by posunul anotované pozice uvnitř textového pole.
        with path.open(encoding="utf-8", newline="") as stream:
            yield csv.DictReader(stream)
    except (OSError, csv.Error, KeyError, ValueError) as error:
        msg = f"Soubor {path.name} nejde přečíst: {type(error).__name__}."
        raise InvalidInputError(msg) from None


@dataclass(frozen=True)
class ExtNotesFiles:
    """Ověřené soubory externích zpráv a anotací."""

    config: ExtNotesConfig
    notes: Path
    labels: Path

    def read(self) -> AnnotatedCorpus:
        """Ověří otisky, pozice a sloučí anotace téhož místa.

        Returns:
            Zprávy s aspoň jedním správně detekovaným místem.

        Raises:
            InvalidInputError: Soubor nelze přečíst, otisk či pozice nesouhlasí.
        """
        sources = {}
        for path, expected in (
            (self.notes, self.config.notes),
            (self.labels, self.config.labels),
        ):
            digest = file_sha256(path)
            if digest != expected.sha256:
                msg = f"Otisk souboru {path.name} nesouhlasí s konfigurací."
                raise InvalidInputError(msg)
            sources[path.name] = digest
        with _csv_rows(self.notes) as rows:
            notes = {}
            for raw in rows:
                note = _NoteRow.model_validate(raw)
                notes[note.row_id] = note
        labels: dict[ExtNoteId, dict[MentionSpan, list[NegationLabel]]] = defaultdict(
            lambda: defaultdict(list)
        )
        mismatched = 0
        with _csv_rows(self.labels) as rows:
            for raw in rows:
                if raw["detection"] == "no":
                    continue
                row = _LabelRow.model_validate(raw)
                text = notes[row.row_id].text
                if text[row.start : row.end] != row.trigger_word:
                    mismatched += 1
                labels[row.row_id][MentionSpan(row.start, row.end)].append(row.negation)
        if mismatched:
            msg = f"Pozice anotací nesouhlasí s textem: {mismatched} míst."
            raise InvalidInputError(msg)
        annotated = []
        for row_id, spans in labels.items():
            note = notes[row_id]
            annotated.append(
                AnnotatedNote(
                    row_id,
                    note.subject_id,
                    note.text,
                    {span: merged_label(values) for span, values in spans.items()},
                )
            )
        return AnnotatedCorpus(tuple(annotated), sources)
