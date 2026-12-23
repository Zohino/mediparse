"""Čtení externích anotací nad vymyšlenými zprávami bez úniku do chyb."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from mediparse.domain.assertion_evaluation import NegationLabel
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.mention_span import MentionSpan
from mediparse.infrastructure.ext_notes import ExtNotesFiles
from tests.assertion_support import write_ext_notes

if TYPE_CHECKING:
    from pathlib import Path


def test_reads_annotations(tmp_path: Path) -> None:
    """Pozice přežijí CSV escapování, chybné detekce se vyřadí a rozpor sloučí."""
    text = 'Invented, "note"\r\nzebrafever and cough'
    notes = [
        {"row_id": "11.0", "subject_id": "1.0", "text": text},
        {"row_id": "12", "subject_id": "2", "text": "unannotated"},
    ]
    labels = [
        {
            "row_id": "11.0",
            "trigger_word": "zebrafever",
            "start": str(text.index("zebrafever")),
            "end": str(text.index("zebrafever") + len("zebrafever")),
            "detection": "yes",
            "negation": label,
        }
        for label in ("yes", "no")
    ]
    labels.extend(
        {**labels[0], "detection": "no", "negation": label} for label in ("-", "yes")
    )
    labels.append({
        "row_id": "11",
        "trigger_word": "cough",
        "start": str(text.index("cough")),
        "end": str(len(text)),
        "detection": "yes",
        "negation": "no",
    })
    config = write_ext_notes(tmp_path, notes, labels)
    corpus = ExtNotesFiles(
        config, tmp_path / "notes.csv", tmp_path / "labels.csv"
    ).read()
    assert corpus.sources == {
        "notes.csv": config.notes.sha256,
        "labels.csv": config.labels.sha256,
    }
    assert len(corpus.notes) == 1
    note = corpus.notes[0]
    assert (note.note_row_id, note.subject_id, note.text) == (11, 1, text)
    assert note.labels == {
        MentionSpan(
            text.index("zebrafever"), text.index("zebrafever") + len("zebrafever")
        ): NegationLabel.UNSURE,
        MentionSpan(text.index("cough"), len(text)): NegationLabel.NO,
    }


@pytest.mark.parametrize(
    ("invalid", "expected"),
    [
        ("position", "Pozice anotací nesouhlasí s textem: 2 míst."),
        ("hash", "Otisk souboru notes.csv nesouhlasí s konfigurací."),
        ("missing-note", "Soubor labels.csv nejde přečíst: KeyError."),
        ("negation", "Soubor labels.csv nejde přečíst: ValidationError."),
        ("end", "Soubor labels.csv nejde přečíst: ValidationError."),
    ],
)
def test_refuses_invalid_input(tmp_path: Path, invalid: str, expected: str) -> None:
    """Neplatné vstupy odmítne bez zveřejnění textu nebo identifikátoru."""
    notes = [{"row_id": 90000017, "subject_id": 1, "text": "zebrafever"}]
    labels = [
        {
            "row_id": 90000018 if invalid == "missing-note" else 90000017,
            "trigger_word": "zebrafever",
            "start": 1 if invalid == "position" else 0,
            "end": "zebrafever" if invalid == "end" else 10,
            "detection": "yes",
            "negation": "-" if invalid == "negation" else "yes",
        }
    ]
    if invalid == "position":
        labels.append(dict(labels[0]))
    config = write_ext_notes(tmp_path, notes, labels)
    if invalid == "hash":
        with (tmp_path / "notes.csv").open("a", encoding="utf-8") as stream:
            stream.write("\n")
    with pytest.raises(InvalidInputError) as caught:
        ExtNotesFiles(config, tmp_path / "notes.csv", tmp_path / "labels.csv").read()
    assert str(caught.value) == expected
