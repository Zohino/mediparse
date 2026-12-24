"""Díly a provenance nálezů s nezávislými očekáváními S77."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import pytest
from pydantic import ValidationError

from mediparse.application.mention_tagging import MentionAssembly, ShardTagging
from mediparse.domain.input_note import InputNote
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.language import Language
from mediparse.domain.mention_span import MentionSpan
from mediparse.domain.model_mentions import (
    MentionManifest,
    MentionType,
    ModelMention,
    NerConfig,
)
from mediparse.domain.shard import Shard
from mediparse.infrastructure.file_digest import FileArtifact
from mediparse.infrastructure.json_file import JsonModelFile
from mediparse.infrastructure.note_mentions_table import ParquetNoteMentions
from mediparse.infrastructure.note_table import ParquetNoteTable
from mediparse.infrastructure.package_versions import InstalledEnvironment
from tests.mention_support import MODEL, SENTENCES
from tests.support import fixed_revision

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path


@dataclass(frozen=True)
class Tagger:
    """Pevné nálezy syntetických slov místo modelové inference."""

    @staticmethod
    def tag(texts: Sequence[str]) -> list[tuple[ModelMention, ...]]:
        """Označí jednoslovné texty podle předem daného orákula.

        Returns:
            Jediný úsek nebo prázdný výsledek na text.
        """
        mentions = {
            "Pain": (ModelMention(MentionSpan(0, 4), MentionType.PROBLEM),),
            "CT": (ModelMention(MentionSpan(0, 2), MentionType.TEST),),
            "aspirin": (ModelMention(MentionSpan(0, 7), MentionType.TREATMENT),),
            "": (),
        }
        return [mentions[text] for text in texts]


def test_shards_and_assembly(tmp_path: Path) -> None:
    """Pět zpráv se dělí na dvě a tři; ruční počty jsou 2, 1, 1."""
    cohort = ParquetNoteTable(tmp_path / "cohort.parquet")
    cohort.write([
        InputNote(f"{index}-DS-1", index, Language.EN, text, frozenset())
        for index, text in enumerate(("Pain", "", "CT", "aspirin", "Pain"), 1)
    ])
    parts = tuple(
        ParquetNoteMentions(tmp_path / f"part-{index}.parquet") for index in (1, 2)
    )
    for index, part in enumerate(parts, 1):
        ShardTagging(Shard(index=index, count=2), cohort, Tagger(), part).run()
    assert [len(list(part.read())) for part in parts] == [2, 3]
    config = tmp_path / "config.json"
    config.write_text(
        NerConfig(sentences=SENTENCES, models={"stanza-i2b2": MODEL}).model_dump_json(),
        encoding="utf-8",
    )
    target = ParquetNoteMentions(tmp_path / "mentions.parquet")
    assembly = MentionAssembly(
        cohort=cohort,
        parts=parts,
        sink=target,
        cohort_file=FileArtifact(cohort.path),
        mentions_file=FileArtifact(target.path),
        config_file=FileArtifact(config),
        model=MODEL,
        sentences=SENTENCES,
        environment=InstalledEnvironment(("python",), fixed_revision),
        manifest=JsonModelFile(tmp_path / "manifest.json"),
    )
    assembly.run()
    assert [note.note_id for note in target.read()] == [
        "1-DS-1",
        "2-DS-1",
        "3-DS-1",
        "4-DS-1",
        "5-DS-1",
    ]
    manifest = MentionManifest.model_validate_json(
        (tmp_path / "manifest.json").read_bytes()
    )
    assert manifest.notes == 5
    assert manifest.shards == 2
    assert manifest.counts == {
        MentionType.PROBLEM: 2,
        MentionType.TEST: 1,
        MentionType.TREATMENT: 1,
    }
    missing = tmp_path / "missing.json"
    with pytest.raises(InvalidInputError, match="Počet zpráv"):
        replace(assembly, parts=parts[:1], manifest=JsonModelFile(missing)).run()
    assert not missing.exists()


def test_stanza_revision_mismatch_refused() -> None:
    """Jiná revize děliče a Stanzy se odmítne při načtení configu."""
    with pytest.raises(ValidationError, match="stejný model a revizi"):
        NerConfig(
            sentences=SENTENCES,
            models={"stanza-i2b2": MODEL.model_copy(update={"revision": "b" * 40})},
        )
