"""Slovníkové tvary angličtiny, oddělovače a determinismus spaCy."""

from __future__ import annotations

import re
from unittest.mock import Mock

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from mediparse.domain.inputs import InvalidInputError
from mediparse.infrastructure import spacy_lemmatizer
from mediparse.infrastructure.spacy_lemmatizer import SpacyLemmatizer


@pytest.fixture(scope="module")
def lemmatizer() -> SpacyLemmatizer:
    """Načte anglický model pro příklady i vlastnosti.

    Returns:
        Lemmatizátor se skutečným modelem.
    """
    return SpacyLemmatizer.load()


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "The patient was admitted with pneumonia.",
            "the patient be admit with pneumonia.",
        ),
        ("Denies fevers.", "deny fever."),
        ("Denies fevers.\n\nMedications: none", "deny fever.\n\nmedication: none"),
        ("History of Pneumonia.", "history of pneumonia."),
        ("Medications: unremarkable", "medication: unremarkable"),
        ("Discharge Diagnoses: pneumonia", "discharge diagnosis: pneumonia"),
        ("Patient is a non-smoker.", "patient be a non-smoker."),
        ("___ was admitted", "___ be admit"),
        ("BP 120/80, 10mg daily", "bp 120/80, 10mg daily"),
    ],
)
def test_english_lemmatize_returns_dictionary_forms(
    lemmatizer: SpacyLemmatizer, text: str, expected: str
) -> None:
    """Základní tvary odpovídají gramatickému orákulu z briefu."""
    assert lemmatizer.lemmatize(text) == expected


@settings(deadline=None)
@given(
    text=st.lists(
        st.sampled_from((
            "Patient",
            "is",
            "admitted",
            "pneumonia",
            "___",
            " ",
            "\n",
            "\t",
            "\r\n",
        )),
        max_size=40,
    ).map("".join)
)
def test_lemmatize_preserves_separators_and_markers(
    lemmatizer: SpacyLemmatizer, text: str
) -> None:
    """Přepis tokenů zachová všechny mezery, nové řádky i značky anonymizace."""
    result = lemmatizer.lemmatize(text)
    assert re.findall(r"\s+", result) == re.findall(r"\s+", text)
    assert result.count("___") == text.count("___")


def test_lemmatize_is_deterministic(lemmatizer: SpacyLemmatizer) -> None:
    """Opakované volání nad stejným textem dává stejný výstup."""
    text = "Patient is a non-smoker.\n___ was admitted with pneumonia."
    assert lemmatizer.lemmatize(text) == lemmatizer.lemmatize(text)


def test_load_refuses_missing_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """Chybějící nainstalovaný model se přeloží na doménovou chybu."""
    monkeypatch.setattr(
        spacy_lemmatizer.spacy, "load", Mock(side_effect=OSError("missing model"))
    )
    with pytest.raises(InvalidInputError, match="en_core_web_sm"):
        SpacyLemmatizer.load()
