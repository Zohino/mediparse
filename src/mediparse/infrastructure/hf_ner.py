"""Připnutý transformer nad společnými klinickými větami."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from mediparse.domain.mention_span import MentionSpan
from mediparse.domain.model_mentions import MentionType, ModelMention
from mediparse.infrastructure.hf_encoder import model_errors, pinned_snapshot
from mediparse.infrastructure.torch_device import require_device

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mediparse.domain.model_mentions import NerModel
    from mediparse.domain.representation import Device


class SentenceSplitter(Protocol):
    """Dělení dávek zpráv pro vstup transformeru."""

    def spans(self, texts: Sequence[str]) -> list[list[MentionSpan]]:
        """Vrátí úseky vět v pořadí textů."""


class SentenceClassifier(Protocol):
    """Klasifikátor vět s dávkou zvolenou pro konkrétní volání."""

    def __call__(self, texts: list[str], /, *, batch_size: int) -> list[list[dict]]:
        """Vrátí nálezy vět v pořadí vstupů."""


@dataclass(frozen=True)
class TransformerTagger:
    """Dávkové označení vět a návrat úseků k původním zprávám."""

    classify: SentenceClassifier
    sentences: SentenceSplitter
    sentence_batch: int
    single_note_sentence_batch: int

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
            # Výplň na nejdelší větu zpomaluje jednu zprávu; přes více zpráv
            # ji zmenší řazení podle délky a větší dávka využije GPU lépe.
            tagged = self.classify(
                [item[2] for item in sentences],
                batch_size=self.single_note_sentence_batch
                if len(texts) == 1
                else self.sentence_batch,
            )
            for (index, span, _), mentions in zip(sentences, tagged, strict=True):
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


def load_transformer(
    model: NerModel,
    sentences: SentenceSplitter,
    *,
    device: Device,
    sentence_batch: int,
    single_note_sentence_batch: int,
) -> TransformerTagger:
    """Načte model a tokenizér z jednoho snapshotu ve float32.

    Returns:
        Klasifikátor s hotovým skládáním úseků a dělením dlouhých vět.
    """
    require_device(device)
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
                device=device,
                dtype=torch.float32,
            ),
            sentences,
            sentence_batch,
            single_note_sentence_batch,
        )
