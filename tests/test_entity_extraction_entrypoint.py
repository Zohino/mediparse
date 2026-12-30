"""Extrakce konstruované kohorty s ručním orákulem S76."""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import replace
from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from mediparse.domain.mention_span import MentionSpan
from mediparse.domain.model_mentions import (
    MentionManifest,
    MentionType,
    ModelMention,
    NoteMentions,
)
from mediparse.domain.note_slots import SlotManifest
from mediparse.entrypoints.entity_extraction import EntityExtractionPaths, run
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.infrastructure.file_digest import file_sha256
from mediparse.infrastructure.json_file import JsonModelFile
from mediparse.infrastructure.note_mentions_table import ParquetNoteMentions
from mediparse.infrastructure.note_texts_parquet import NoteTextTable
from tests.mention_support import ENVIRONMENT, MODEL, SENTENCES
from tests.note_slots_support import EXPECTED, TEXT
from tests.support import (
    REPOSITORY_ASSERTION_RULES,
    REPOSITORY_DIAGNOSIS_CANDIDATES,
    REPOSITORY_ENTITY_SELECTION,
    REPOSITORY_EXTRACTION_CATEGORIES,
    REPOSITORY_EXTRACTION_TERMS,
    REPOSITORY_SECTION_HEADERS,
    fixed_revision,
)

if TYPE_CHECKING:
    from pathlib import Path


def _paths(tmp_path: Path) -> EntityExtractionPaths:
    return EntityExtractionPaths(
        cohort=tmp_path / "cohort.parquet",
        terms=REPOSITORY_EXTRACTION_TERMS,
        candidates=REPOSITORY_DIAGNOSIS_CANDIDATES,
        lexicon=REPOSITORY_SECTION_HEADERS,
        categories=REPOSITORY_EXTRACTION_CATEGORIES,
        selection=REPOSITORY_ENTITY_SELECTION,
        assertion=REPOSITORY_ASSERTION_RULES,
        slots=tmp_path / "slots.parquet",
        manifest=tmp_path / "manifest.json",
    )


def test_extraction_of_cohort(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Tabulka i nulové součty a otisky souhlasí s orákulem T3."""
    paths = _paths(tmp_path)
    NoteTextTable(paths.cohort).write([
        ("synthetic-note-a", TEXT),
        ("synthetic-note-b", "No pneumonia."),
        ("synthetic-note-c", "Possible COPD."),
        ("synthetic-note-d", "COPD."),
    ])
    with caplog.at_level(logging.INFO):
        assert run(paths=paths, environ={}, revision=fixed_revision) is ExitCode.OK
    table = pq.read_table(paths.slots)
    assert table.schema == pa.schema([
        pa.field("note_id", pa.string(), nullable=False),
        pa.field("category", pa.string(), nullable=False),
        pa.field("entity_class", pa.string(), nullable=False),
        pa.field("entity", pa.string(), nullable=False),
        pa.field("status", pa.string(), nullable=False),
        pa.field("selected", pa.bool_(), nullable=False),
    ])
    assert [tuple(row.values()) for row in table.to_pylist()] == [
        ("synthetic-note-a", *row) for row in EXPECTED
    ] + [
        ("synthetic-note-c", "diagnoses", "diagnoses", "copd", "uncertain", True),
        ("synthetic-note-d", "diagnoses", "diagnoses", "copd", "affirmed", True),
    ]
    manifest = json.loads(paths.manifest.read_text(encoding="utf-8"))
    assert list(manifest["counts"]) == sorted(manifest["counts"])
    assert list(manifest["counts"]["diagnoses"]) == sorted(
        manifest["counts"]["diagnoses"]
    )
    assert manifest["links"] == {}
    assert "Převod úseků modelu" not in caplog.text
    assert manifest["notes"] == 4
    assert manifest["counts"]["diagnoses"]["copd"] == {"affirmed": 2, "uncertain": 1}
    assert manifest["counts"]["diagnoses"]["pneumonia"] == {
        "affirmed": 0,
        "uncertain": 0,
    }
    assert {key: len(entities) for key, entities in manifest["counts"].items()} == {
        "diagnoses": 131,
        "symptoms": 28,
        "procedures": 36,
        "health_factors": 16,
        "allergies": 225,
        "home_medications": 225,
        "hospital_medications": 225,
    }
    for key in ("slots", "cohort"):
        assert (
            manifest[key + "_sha256"]
            == hashlib.sha256(getattr(paths, key).read_bytes()).hexdigest()
        )
    assert manifest["configs_sha256"] == {
        key: hashlib.sha256(getattr(paths, key).read_bytes()).hexdigest()
        for key in (
            "terms",
            "candidates",
            "lexicon",
            "categories",
            "selection",
            "assertion",
        )
    }
    assert manifest["environment"]["source"] == fixed_revision().model_dump(mode="json")
    assert "4 zpráv, 12 záznamů entit" in caplog.text
    assert "synthetic-note-" not in caplog.text
    assert "Patient with diabetes" not in caplog.text


def _model_paths(
    tmp_path: Path, texts: list[tuple[str, str]], tagged: list[NoteMentions]
) -> EntityExtractionPaths:
    paths = replace(
        _paths(tmp_path),
        mentions=tmp_path / "mentions.parquet",
        mentions_manifest=tmp_path / "mentions.json",
    )
    assert paths.mentions is not None
    assert paths.mentions_manifest is not None
    NoteTextTable(paths.cohort).write(texts)
    ParquetNoteMentions(paths.mentions).write(tagged)
    JsonModelFile(paths.mentions_manifest).write(
        MentionManifest(
            mentions_sha256=file_sha256(paths.mentions),
            cohort_sha256=file_sha256(paths.cohort),
            config_sha256="0" * 64,
            model=MODEL,
            sentences=SENTENCES,
            environment=ENVIRONMENT,
            notes=len(texts),
            shards=1,
            counts={},
        )
    )
    return paths


def test_unlinked_mention_keeps_negation(tmp_path: Path) -> None:
    """Úsek mimo slovník nesmaže signál popření výčtu."""
    paths = _model_paths(
        tmp_path,
        [("synthetic-note-a", "No focal deficits or pneumonia.")],
        [
            NoteMentions(
                "synthetic-note-a",
                tuple(
                    ModelMention(MentionSpan(*span), MentionType.PROBLEM)
                    for span in ((0, 17), (21, 30))
                ),
            )
        ],
    )
    assert run(paths=paths, environ={}, revision=fixed_revision) is ExitCode.OK
    assert pq.read_table(paths.slots).num_rows == 0
    manifest = json.loads(paths.manifest.read_text(encoding="utf-8"))
    assert manifest["links"]["problem"] == {"linked": 1, "unlinked": 1}


def test_extraction_from_model_mentions(tmp_path: Path) -> None:
    """Pouze první zmínka diabetu projde společnými vrstvami."""
    start = TEXT.index("diabetes")
    paths = _model_paths(
        tmp_path,
        [("synthetic-note-a", TEXT)],
        [
            NoteMentions(
                "synthetic-note-a",
                (ModelMention(MentionSpan(start, start + 8), MentionType.PROBLEM),),
            )
        ],
    )
    assert run(paths=paths, environ={}, revision=fixed_revision) is ExitCode.OK
    assert [
        tuple(row.values())[1:] for row in pq.read_table(paths.slots).to_pylist()
    ] == [("diagnoses", "diagnoses", "diabetes", "affirmed", True)]
    assert paths.mentions is not None
    assert (
        json.loads(paths.manifest.read_text(encoding="utf-8"))["mentions_sha256"]
        == hashlib.sha256(paths.mentions.read_bytes()).hexdigest()
    )


@pytest.mark.parametrize(
    "ids",
    [
        ["synthetic-note-b", "synthetic-note-a"],
        ["synthetic-note-a"],
        ["synthetic-note-a", "synthetic-note-b", "synthetic-note-c"],
    ],
)
def test_mentions_of_other_cohort_refused(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, ids: list[str]
) -> None:
    """Neshoda identity i délky proudu je odmítnutá bez identifikátorů."""
    paths = _model_paths(
        tmp_path,
        [("synthetic-note-a", TEXT), ("synthetic-note-b", TEXT)],
        [NoteMentions(note_id, ()) for note_id in ids],
    )
    assert run(paths=paths, environ={}, revision=fixed_revision) is ExitCode.REFUSED
    assert "synthetic-note-" not in caplog.text
    assert not paths.manifest.exists()


@pytest.mark.parametrize("changed", ["cohort", "mentions"])
def test_mentions_of_changed_text_refused(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, changed: str
) -> None:
    """Otisky odmítnou změněné texty i nálezy při stejné identitě."""
    paths = _model_paths(
        tmp_path, [("synthetic-note-a", TEXT)], [NoteMentions("synthetic-note-a", ())]
    )
    if changed == "cohort":
        NoteTextTable(paths.cohort).write([
            ("synthetic-note-a", "Changed synthetic text.")
        ])
    else:
        assert paths.mentions is not None
        ParquetNoteMentions(paths.mentions).write([
            NoteMentions(
                "synthetic-note-a",
                (ModelMention(MentionSpan(0, 1), MentionType.PROBLEM),),
            )
        ])
    assert run(paths=paths, environ={}, revision=fixed_revision) is ExitCode.REFUSED
    assert changed + "_sha256" in caplog.text
    assert not paths.manifest.exists()


def test_manifest_without_links_loads() -> None:
    """Dřívější manifest pravidel nevyžaduje nová pole."""
    manifest = SlotManifest.model_validate_json(
        json.dumps({
            "slots_sha256": "0" * 64,
            "cohort_sha256": "1" * 64,
            "configs_sha256": {},
            "environment": ENVIRONMENT.model_dump(mode="json"),
            "notes": 1,
            "counts": {},
        })
    )
    assert manifest.links == {}
    assert manifest.mentions_sha256 is None


def test_links_accumulate_across_notes(tmp_path: Path) -> None:
    """Ruční počty rozliší propojené úseky i jejich součet přes zprávy."""
    paths = _model_paths(
        tmp_path,
        [("synthetic-note-a", "pneumonia xyzzy"), ("synthetic-note-b", "COPD xyzzy")],
        [
            NoteMentions(
                "synthetic-note-a",
                (
                    ModelMention(MentionSpan(0, 9), MentionType.PROBLEM),
                    ModelMention(MentionSpan(10, 15), MentionType.PROBLEM),
                ),
            ),
            NoteMentions(
                "synthetic-note-b",
                (
                    ModelMention(MentionSpan(0, 4), MentionType.PROBLEM),
                    ModelMention(MentionSpan(5, 10), MentionType.TEST),
                ),
            ),
        ],
    )
    assert run(paths=paths, environ={}, revision=fixed_revision) is ExitCode.OK
    manifest = json.loads(paths.manifest.read_text(encoding="utf-8"))
    assert manifest["links"] == {
        "problem": {"linked": 2, "unlinked": 1},
        "test": {"linked": 0, "unlinked": 1},
        "treatment": {"linked": 0, "unlinked": 0},
    }


@pytest.mark.parametrize(
    ("span", "expected"),
    [
        (MentionSpan(0, 10), ExitCode.REFUSED),
        (MentionSpan(5, 5), ExitCode.REFUSED),
        (MentionSpan(0, 9), ExitCode.OK),
    ],
)
def test_model_mention_boundaries(
    tmp_path: Path, span: MentionSpan, expected: ExitCode
) -> None:
    """Devět znaků pneumonie přijme koncovou hranici a odmítne přesah i prázdno."""
    paths = _model_paths(
        tmp_path,
        [("synthetic-note-a", "pneumonia")],
        [
            NoteMentions(
                "synthetic-note-a", (ModelMention(span, MentionType.PROBLEM),)
            ),
        ],
    )
    assert run(paths=paths, environ={}, revision=fixed_revision) is expected


def test_model_mention_keeps_assertion_context(tmp_path: Path) -> None:
    """Not v názvu výkonu nepopírá sepsi ani při výběru samotné sepse."""
    paths = _model_paths(
        tmp_path,
        [("synthetic-note-a", "Do not resuscitate, sepsis.")],
        [
            NoteMentions(
                "synthetic-note-a",
                (ModelMention(MentionSpan(20, 26), MentionType.PROBLEM),),
            )
        ],
    )
    assert run(paths=paths, environ={}, revision=fixed_revision) is ExitCode.OK
    assert [
        tuple(row.values())[1:] for row in pq.read_table(paths.slots).to_pylist()
    ] == [
        ("diagnoses", "diagnoses", "sepsis", "affirmed", False),
    ]
    manifest = json.loads(paths.manifest.read_text(encoding="utf-8"))
    assert manifest["links"]["problem"] == {"linked": 1, "unlinked": 0}
