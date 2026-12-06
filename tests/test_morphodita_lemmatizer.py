"""Slovníkové tvary, zápor a zachování hranic textu se skutečným modelem."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from mediparse.domain.inputs import InvalidInputError
from mediparse.infrastructure.morphodita_lemmatizer import MorphoditaLemmatizer
from mediparse.infrastructure.morphodita_model import CZECH_TAGGER, ENGLISH_TAGGER
from tests.support import REPOSITORY

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture(scope="module")
def lemmatizer() -> MorphoditaLemmatizer:
    """Načte skutečný model jednou pro všechny příklady.

    Returns:
        Lemmatizátor s ověřeným modelem.
    """
    return MorphoditaLemmatizer.load(CZECH_TAGGER, REPOSITORY / CZECH_TAGGER.path)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "Pacient s pneumonií a chronickou obstrukční plicní nemocí byl přijat pro fibrilaci síní.",
            "pacient s pneumonie a chronický obstrukční plicní nemoc být přijmout pro fibrilace síň.",
        ),
        (
            "Pacient neužívá léky, nekouří, břicho nebolestivé.",
            "pacient neužívat lék, nekouřit, břicho nebolestivý.",
        ),
        (
            "Bez nevolnosti, neurologický nález negativní.",
            "bez nevolnost, neurologický nález negativní.",
        ),
        ("Pacientka ___ přijata.", "pacientka ___ přijmout."),
        (" Pacient přijat.", " pacient přijmout."),
        ("", ""),
    ],
)
def test_lemmatize_returns_dictionary_forms(
    lemmatizer: MorphoditaLemmatizer, text: str, expected: str
) -> None:
    """PDT základní tvary zachovají klinický zápor i značku anonymizace."""
    assert lemmatizer.lemmatize(text) == expected


@pytest.fixture(scope="module", params=[CZECH_TAGGER, ENGLISH_TAGGER])
def multilingual_lemmatizer(request: pytest.FixtureRequest) -> MorphoditaLemmatizer:
    """Načte model pro ověření obou tagsetů.

    Returns:
        Lemmatizátor zvoleného jazyka.
    """
    return MorphoditaLemmatizer.load(request.param, REPOSITORY / request.param.path)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "The patient was admitted with pneumonia.",
            "the patient be admit with pneumonia.",
        ),
        ("Denies fevers.", "deny fever."),
        ("History of Pneumonia.", "history of pneumonia."),
        ("Medications: unremarkable", "medication: unremarkable"),
        ("non-smoker, nontender", "non-smoker, nontender"),
        ("COPD ___ 120/80", "copd ___ 120/80"),
    ],
)
def test_english_lemmatize_returns_dictionary_forms(text: str, expected: str) -> None:
    """Anglické základní tvary zachovají záporné předpony."""
    model = MorphoditaLemmatizer.load(ENGLISH_TAGGER, REPOSITORY / ENGLISH_TAGGER.path)
    assert model.lemmatize(text) == expected


@settings(deadline=None)
@given(
    text=st.one_of(
        # Parquet nese platné UTF-8, proto osamocené surrogates na vstup nepřijdou.
        st.text(
            alphabet=st.characters(
                blacklist_characters="\x00", blacklist_categories=("Cs",)
            )
        ),
        st.lists(
            st.sampled_from([
                "pacient",
                "pneumonií",
                "nevolnosti",
                "nekouří",
                "___",
                "ne",
                "123",
                "3.5",
                ",",
                ".",
                " ",
                "\n",
                "😀",
                "ß",
                "ﬁ",
            ])
        ).map("".join),
    )
)
def test_lemmatize_keeps_non_word_characters(
    multilingual_lemmatizer: MorphoditaLemmatizer, text: str
) -> None:
    """Nahrazení tokenů zachová všechny neslovní znaky v původním pořadí."""
    model = multilingual_lemmatizer
    assert re.sub(r"\w+", "", model.lemmatize(text)) == re.sub(
        r"\w+", "", text.lower() if model.lowercase else text
    )


def test_load_rejects_missing_model(tmp_path: Path) -> None:
    """Chybějící model se odmítne s návodem k instalaci."""
    path = tmp_path / "missing.tagger"
    with pytest.raises(InvalidInputError, match="mediparse-morphodita-model") as error:
        MorphoditaLemmatizer.load(CZECH_TAGGER, path)
    assert str(path) in str(error.value)


def test_lemmatize_rejects_nul(lemmatizer: MorphoditaLemmatizer) -> None:
    """NUL nesmí tiše ukončit lemmatizaci v C++ rozhraní."""
    with pytest.raises(InvalidInputError, match="NUL"):
        lemmatizer.lemmatize("a\x00 nemocí")
