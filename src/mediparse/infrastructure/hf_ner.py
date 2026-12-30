"""Připnutý transformer nad společnými klinickými větami."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from mediparse.domain.mention_span import MentionSpan
from mediparse.domain.model_mentions import MentionType, ModelMention
from mediparse.infrastructure.hf_encoder import model_errors, pinned_snapshot
from mediparse.infrastructure.torch_device import require_device

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from mediparse.domain.model_mentions import NerModel


class SentenceSplitter(Protocol):
    """Dělení dávek zpráv pro vstup transformeru."""

    def spans(self, texts: Sequence[str]) -> list[list[MentionSpan]]:
        """Vrátí úseky vět v pořadí textů."""


@dataclass(frozen=True)
class TransformerTagger:
    """Dávkové označení vět a návrat úseků k původním zprávám."""

    classify: Callable[[list[str]], list[list[dict]]]
    sentences: SentenceSplitter

    def tag(self, texts: Sequence[str]) -> list[tuple[ModelMention, ...]]:
        """Seřadí věty podle délky a obnoví souřadnice i pořadí nálezů.

        Returns:
            Nálezy zpráv v pořadí vstupu.
        """
        with model_errors("Transformer NER"):
            sentences = []
            for index, (text, spans) in enumerate(
                zip(texts, self.sentences.spans(texts), strict=True)
            ):
                sentences.extend(
                    (index, span, text[span.start : span.end]) for span in spans
                )
            # Podobně dlouhé věty v dávce šetří výplň.
            sentences.sort(key=lambda item: -len(item[2]))
            result: list[list[ModelMention]] = [[] for _ in texts]
            if not sentences:
                return [() for _ in texts]
            for (index, span, _), mentions in zip(
                sentences, self.classify([item[2] for item in sentences]), strict=True
            ):
                result[index].extend(
                    ModelMention(
                        MentionSpan(
                            span.start + mention["start"], span.start + mention["end"]
                        ),
                        MentionType(mention["entity_group"].lower()),
                    )
                    for mention in mentions
                )
            return [tuple(sorted(mentions)) for mentions in result]


def load_transformer(model: NerModel, sentences: SentenceSplitter) -> TransformerTagger:
    """Načte model a tokenizér z jednoho snapshotu ve float32.

    Returns:
        Klasifikátor s hotovým skládáním úseků a dělením dlouhých vět.
    """
    require_device("cuda")
    import torch
    from transformers import pipeline

    with model_errors("Transformer NER"):
        directory = pinned_snapshot(model.model, model.revision)
        return TransformerTagger(
            pipeline(
                "token-classification",
                model=directory,
                tokenizer=directory,
                aggregation_strategy="first",
                stride=64,
                # Dávka se doplňuje na nejdelší větu, i výčet bez teček;
                # dva procesy sdílejí 6 GB karty, proto omezujeme výplň.
                batch_size=128,
                device=0,
                dtype=torch.float32,
            ),
            sentences,
        )
