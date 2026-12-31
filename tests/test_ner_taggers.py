"""Ruční souřadnice nálezů v dávkách bez skutečných vah."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest

from mediparse.domain.mention_span import MentionSpan
from mediparse.domain.model_mentions import MentionType, ModelMention
from mediparse.infrastructure.hf_ner import TransformerTagger
from mediparse.infrastructure.stanza_ner import StanzaSentences, StanzaTagger

if TYPE_CHECKING:
    from collections.abc import Sequence


@dataclass(frozen=True)
class Sentences:
    """Pevné úseky vět ručně odpočítaných syntetických textů."""

    @staticmethod
    def spans(texts: Sequence[str]) -> list[list[MentionSpan]]:
        """Vrátí věty bez normalizace textu.

        Returns:
            Ručně stanovené pozice.
        """
        positions = {
            "Pain.\nCOPD.": [MentionSpan(0, 5), MentionSpan(6, 11)],
            "Severe pain. COPD.": [MentionSpan(0, 12), MentionSpan(13, 18)],
            "": [],
        }
        return [positions[text] for text in texts]


def test_transformer_offsets_and_order() -> None:
    """Věty různých délek se vrátí ke správné zprávě a seřadí."""
    calls = []

    def classify(texts: list[str], *, batch_size: int) -> list[list[dict]]:
        calls.append((texts, batch_size))
        return [
            {
                "Pain.": [],
                "COPD.": [{"entity_group": "problem", "start": 0, "end": 4}],
                "Severe pain.": [{"entity_group": "problem", "start": 7, "end": 11}],
            }[text]
            for text in texts
        ]

    tagger = TransformerTagger(
        classify, Sentences(), sentence_batch=128, single_note_sentence_batch=32
    )
    assert tagger.tag(["Pain.\nCOPD.", "Severe pain. COPD."]) == [
        (ModelMention(MentionSpan(6, 10), MentionType.PROBLEM),),
        (
            ModelMention(MentionSpan(7, 11), MentionType.PROBLEM),
            ModelMention(MentionSpan(13, 17), MentionType.PROBLEM),
        ),
    ]
    assert calls == [(["Severe pain.", "Pain.", "COPD.", "COPD."], 128)]
    calls.clear()
    assert tagger.tag([""]) == [()]
    assert tagger.tag(["", ""]) == [(), ()]
    assert calls == []


def test_stanza_document_types() -> None:
    """Stanza převádí velká písmena typu a zachová pozice vět."""

    def process(texts: list[str]) -> list:
        return [
            SimpleNamespace(
                ents=[SimpleNamespace(start_char=6, end_char=10, type="PROBLEM")]
                if text
                else [],
                sentences=[
                    SimpleNamespace(tokens=[SimpleNamespace(start_char=0, end_char=5)]),
                    SimpleNamespace(
                        tokens=[SimpleNamespace(start_char=6, end_char=11)]
                    ),
                ]
                if text
                else [],
            )
            for text in texts
        ]

    assert StanzaTagger(process).tag(["Pain.\nCOPD.", ""]) == [
        (ModelMention(MentionSpan(6, 10), MentionType.PROBLEM),),
        (),
    ]
    assert StanzaSentences(process).spans(["Pain.\nCOPD.", ""]) == [
        [MentionSpan(0, 5), MentionSpan(6, 11)],
        [],
    ]


@pytest.mark.parametrize(
    ("texts", "expected_batch_size"),
    [
        (["Pain.\nCOPD."], 32),
        (["Pain.\nCOPD.", "Severe pain. COPD."], 128),
    ],
)
def test_transformer_sentence_batch_depends_on_note_count(
    texts: list[str],
    expected_batch_size: int,
) -> None:
    """Jedna zpráva dostane 32 vět, dvě zprávy dávku 128 vět."""
    classify = Mock(side_effect=lambda texts, **_: [[] for _ in texts])
    tagger = TransformerTagger(
        classify, Sentences(), sentence_batch=128, single_note_sentence_batch=32
    )

    tagger.tag(texts)

    assert classify.call_args.kwargs == {"batch_size": expected_batch_size}
