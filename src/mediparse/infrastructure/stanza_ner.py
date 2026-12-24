"""Připnutá klinická tokenizace a NER Stanzy na CUDA."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from mediparse.domain.mention_span import MentionSpan
from mediparse.domain.model_mentions import MentionType, ModelMention
from mediparse.infrastructure.hf_encoder import model_errors
from mediparse.infrastructure.torch_device import require_device

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from stanza import Document

    from mediparse.domain.model_mentions import NerModel


@dataclass(frozen=True)
class StanzaSentences:
    """Dělič vět vracející původní pozice tokenů."""

    process: Callable[[list[str]], list]

    def spans(self, texts: Sequence[str]) -> list[list[MentionSpan]]:
        """Rozdělí dávku zpráv bez změny souřadnic.

        Returns:
            Úseky vět v pořadí textů.
        """
        with model_errors("Stanza"):
            return [_sentence_spans(doc) for doc in self.process(list(texts))]


def _sentence_spans(doc: Document) -> list[MentionSpan]:
    return [
        MentionSpan(sentence.tokens[0].start_char, sentence.tokens[-1].end_char)
        for sentence in doc.sentences
        if sentence.tokens
    ]


@dataclass(frozen=True)
class StanzaTagger:
    """Označení dávky dokumentů klinickými typy i2b2."""

    process: Callable[[list[str]], list]

    def tag(self, texts: Sequence[str]) -> list[tuple[ModelMention, ...]]:
        """Převede úseky Stanzy na doménové typy.

        Returns:
            Seřazené nálezy každé zprávy.
        """
        with model_errors("Stanza"):
            return [
                tuple(
                    sorted(
                        ModelMention(
                            MentionSpan(ent.start_char, ent.end_char),
                            MentionType(ent.type.lower()),
                        )
                        for ent in doc.ents
                    )
                )
                for doc in self.process(list(texts))
            ]


def load_stanza(
    sentences: NerModel, model: NerModel | None = None
) -> Callable[[list[str]], list]:
    """Načte jen připnuté váhy bez proměnlivého resources.json.

    Returns:
        Dávkové zpracování dokumentů na CUDA.
    """
    require_device("cuda")
    import stanza
    from huggingface_hub import snapshot_download

    with model_errors("Stanza"):
        files = {"tokenize_model_path": f"models/tokenize/{sentences.package}.pt"}
        if model is not None:
            files.update({
                "ner_model_path": f"models/ner/{model.package}.pt",
                "ner_pretrain_path": "models/pretrain/mimic.pt",
                "ner_forward_charlm_path": "models/forward_charlm/mimic.pt",
                "ner_backward_charlm_path": "models/backward_charlm/mimic.pt",
            })
        directory = Path(
            snapshot_download(
                sentences.model,
                revision=sentences.revision,
                allow_patterns=list(files.values()),
            )
        )
        # Prázdný registr zabrání stahování resources.json z proměnlivé větve GitHubu;
        # všechny váhy a jejich závislosti předáváme explicitní připnutou cestou.
        with TemporaryDirectory() as temporary:
            resources = Path(temporary) / "resources.json"
            resources.write_text("{}", encoding="utf-8")
            pipeline = stanza.Pipeline(
                "en",
                package=None,
                processors="tokenize,ner" if model is not None else "tokenize",
                download_method=None,
                allow_unknown_language=True,
                resources_filepath=str(resources),
                device="cuda",
                # Dávka se doplňuje na nejdelší větu, i výčet bez teček;
                # dva procesy sdílejí 6 GB karty, proto omezujeme výplň.
                ner_batch_size=32,
                logging_level="ERROR",
                **{key: str(directory / value) for key, value in files.items()},
            )
        return pipeline.bulk_process
