"""Díly a provenance nálezů s nezávislými očekáváními S77."""

from __future__ import annotations

import hashlib
import json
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
    NoteMentions,
)
from mediparse.domain.shard import Shard
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.entrypoints.mention_tagging import AssemblyPaths, run_assembly
from mediparse.infrastructure.file_digest import FileArtifact
from mediparse.infrastructure.json_file import JsonModelFile
from mediparse.infrastructure.note_mentions_table import ParquetNoteMentions
from mediparse.infrastructure.note_table import ParquetNoteTable
from mediparse.infrastructure.package_versions import InstalledEnvironment
from tests.mention_support import MODEL, SENTENCES
from tests.support import fixed_revision, mark_synthetic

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
    assert (
        manifest.mentions_sha256 == hashlib.sha256(target.path.read_bytes()).hexdigest()
    )
    assert (
        manifest.cohort_sha256 == hashlib.sha256(cohort.path.read_bytes()).hexdigest()
    )
    assert manifest.config_sha256 == hashlib.sha256(config.read_bytes()).hexdigest()
    assert manifest.model == MODEL
    assert manifest.sentences == SENTENCES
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


@pytest.mark.parametrize(
    "update",
    [{"revision": "b" * 40}, {"model": "synthetic/other"}],
    ids=["revision", "model"],
)
def test_stanza_model_or_revision_mismatch_refused(update: dict[str, str]) -> None:
    """Jiný model nebo revize děliče a Stanzy se odmítne."""
    with pytest.raises(ValidationError, match="stejný model a revizi"):
        NerConfig(
            sentences=SENTENCES,
            models={"stanza-i2b2": MODEL.model_copy(update=update)},
        )


def test_assembly_entrypoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Entrypoint složí označenou syntetiku i bez modelových balíčků."""
    mark_synthetic(tmp_path)
    monkeypatch.setattr(
        "mediparse.infrastructure.package_versions.installed_versions",
        lambda packages: dict.fromkeys(packages, "synthetic-version"),
    )
    paths = AssemblyPaths(
        cohort=tmp_path / "cohort.parquet",
        config=tmp_path / "config.json",
        parts=(tmp_path / "part.parquet",),
        mentions=tmp_path / "mentions.parquet",
        manifest=tmp_path / "manifest.json",
    )
    ParquetNoteTable(paths.cohort).write([
        InputNote("1-DS-1", 1, Language.EN, "Pain", frozenset())
    ])
    notes = [
        NoteMentions("1-DS-1", (ModelMention(MentionSpan(0, 4), MentionType.PROBLEM),))
    ]
    ParquetNoteMentions(paths.parts[0]).write(notes)
    JsonModelFile(paths.config).write(
        NerConfig(sentences=SENTENCES, models={"stanza-i2b2": MODEL})
    )
    assert (
        run_assembly(
            paths=paths,
            model="stanza-i2b2",
            environ={"CODEX_THREAD_ID": "test"},
            revision=fixed_revision,
        )
        is ExitCode.OK
    )
    assert list(ParquetNoteMentions(paths.mentions).read()) == notes
    manifest = MentionManifest.model_validate_json(paths.manifest.read_bytes())
    assert manifest.environment.source == fixed_revision()
    assert manifest.environment.packages == dict.fromkeys(
        (
            "python",
            "torch",
            "transformers",
            "tokenizers",
            "stanza",
            "pyarrow",
            "pydantic",
            "snakemake",
        ),
        "synthetic-version",
    )


@pytest.mark.parametrize(
    ("target", "update", "message"),
    [
        ("model", {"package": None}, "Balíček musí být neprázdný"),
        ("model", {"package": ""}, "Balíček musí být neprázdný"),
        ("model", {"library": "transformers"}, "Balíček musí být neprázdný"),
        (
            "sentences",
            {"library": "transformers", "package": None},
            "Dělič vět musí používat",
        ),
    ],
)
def test_invalid_ner_library_or_package_refused(
    target: str, update: dict[str, str | None], message: str
) -> None:
    """Chybná knihovna či balíček se odmítne ještě před načítáním vah."""
    config = NerConfig(sentences=SENTENCES, models={"stanza-i2b2": MODEL}).model_dump(
        mode="json"
    )
    if target == "model":
        config["models"]["stanza-i2b2"].update(update)
    else:
        config["sentences"].update(update)
    with pytest.raises(ValidationError, match=message):
        NerConfig.model_validate_json(json.dumps(config))
