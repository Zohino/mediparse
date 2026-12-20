"""Sdílené ověření původu korpusu a výběr odložených textů."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.run_manifest import ensure_lineage

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mediparse.application.ports.experiment import InputTable, NoteCorpus
    from mediparse.application.ports.provenance import Artifact
    from mediparse.domain.evaluation import Prediction
    from mediparse.domain.run_manifest import RunManifest


class InputTables(Protocol):
    """Vstupní tabulky podle lemmatizace a odstranění sekcí."""

    def load(self, *, strip_diagnostic_sections: bool, lemmatized: bool) -> NoteCorpus:
        """Přepínačem lemmatized vybere lemmata; strip_diagnostic_sections řídí odstranění sekcí."""


def trained_corpus(
    training: RunManifest, tables: InputTables, predictions_file: Artifact
) -> tuple[NoteCorpus, str]:
    """Ověří vstupy proti tréninku a vrátí korpus s otiskem predikcí.

    Returns:
        Korpus a otisk predikcí tréninku.
    """
    corpus = tables.load(
        lemmatized=training.input.lemmatized,
        strip_diagnostic_sections=training.input.strip_diagnostic_sections,
    )
    predictions_digest = predictions_file.sha256()
    ensure_lineage(
        training,
        {
            "predictions_sha256": predictions_digest,
            "dataset_sha256": corpus.dataset_sha256,
            "lemmas_sha256": corpus.lemmas_sha256,
            "diagnostic_strip": corpus.strip,
        },
        subject="Vstupy inference neodpovídají tréninku",
    )
    return corpus, predictions_digest


def held_out_texts(
    table: InputTable, predictions: Sequence[Prediction]
) -> dict[str, str]:
    """Vybere texty odložených zpráv v pořadí predikcí.

    Returns:
        Texty podle identifikátorů odložených zpráv.

    Raises:
        InvalidInputError: Některá odložená zpráva nemá text.
    """
    texts = {note.note_id: note.text for note in table.read()}
    missing = sum(item.note_id not in texts for item in predictions)
    if missing:
        # note_id nese subject_id pacienta MIMIC; hláška ani log ho nesmí nést.
        msg = f"Počet odložených zpráv bez textu ve vstupní tabulce: {missing}."
        raise InvalidInputError(msg)
    return {item.note_id: texts[item.note_id] for item in predictions}
