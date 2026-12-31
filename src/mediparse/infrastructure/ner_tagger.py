"""Příprava knihoven NER před měřeným načtením vah."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

from mediparse.infrastructure.hf_ner import load_transformer
from mediparse.infrastructure.stanza_ner import (
    StanzaSentences,
    StanzaTagger,
    load_stanza,
)
from mediparse.infrastructure.torch_device import require_device

if TYPE_CHECKING:
    from collections.abc import Callable

    from mediparse.domain.model_mentions import NerConfig, NerModel
    from mediparse.domain.representation import Device
    from mediparse.infrastructure.hf_ner import TransformerTagger


def prepare_tagger(
    config: NerConfig,
    model: NerModel,
    *,
    device: Device,
    sentence_batch: int,
    single_note_sentence_batch: int,
) -> Callable[[], StanzaTagger | TransformerTagger]:
    """Ověří zařízení a importuje knihovny bez načtení vah.

    Returns:
        Odložené načtení modelu i děliče vět.
    """
    require_device(device)
    # Knihovny importují líně; import by se jinak započítal do načtení modelu.
    import_module("torch._dynamo")
    import_module("stanza")
    import_module("huggingface_hub")

    if model.library == "stanza":
        return lambda: StanzaTagger(
            load_stanza(
                config.sentences, model, device=device, sentence_batch=sentence_batch
            )
        )
    import_module("transformers.pipelines")

    return lambda: load_transformer(
        model,
        StanzaSentences(
            load_stanza(config.sentences, device=device, sentence_batch=sentence_batch)
        ),
        device=device,
        sentence_batch=sentence_batch,
        single_note_sentence_batch=single_note_sentence_batch,
    )
