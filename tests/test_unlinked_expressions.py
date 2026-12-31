"""Konstruované úseky a nezávislá ruční orákula četností S78c."""

from __future__ import annotations

import json
import logging
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import pyarrow.parquet as pq
import pytest

from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.mention_span import MentionSpan
from mediparse.domain.model_mentions import (
    MentionManifest,
    MentionType,
    ModelMention,
    NoteMentions,
)
from mediparse.domain.unlinked_expressions import (
    ExpressionCounts,
    ExpressionFrequency,
    publishable_notes,
)
from mediparse.entrypoints import entity_extraction, unlinked_expressions
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.infrastructure.file_digest import file_sha256
from mediparse.infrastructure.json_file import JsonModelFile
from mediparse.infrastructure.note_mentions_table import ParquetNoteMentions
from mediparse.infrastructure.note_texts_parquet import NoteTextTable
from mediparse.infrastructure.unlinked_expressions_table import (
    ParquetUnlinkedExpressions,
)
from tests.mention_support import ENVIRONMENT, MODEL, SENTENCES
from tests.note_slots_support import extraction_paths
from tests.support import fixed_revision

if TYPE_CHECKING:
    from collections.abc import Sequence

PUBLIC_ROWS = [("problem", "xyzzy sign", 10, 11), ("test", "plugh", 10, 10)]
ALL_ROWS = [
    PUBLIC_ROWS[0],
    ("problem", "plugh", 9, 9),
    PUBLIC_ROWS[1],
    ("treatment", "", 10, 10),
]
CONTRACT_ROWS = [
    ExpressionFrequency(MentionType.PROBLEM, "xyzzy sign", 10, 11),
    ExpressionFrequency(MentionType.TEST, "plugh", 10, 10),
    ExpressionFrequency(MentionType.TREATMENT, "___ mg", 12, 15),
]
FIXTURE = Path(__file__).parent / "fixtures/contracts/unlinked_expressions.parquet"


@pytest.mark.parametrize(
    ("total", "expected"), [(0, 10), (999, 10), (1000, 10), (1001, 11), (331604, 3317)]
)
def test_publishable_notes(total: int, expected: int) -> None:
    """Práh odpovídá ručnímu zaokrouhlení procenta nahoru a minimu deset."""
    assert publishable_notes(total) == expected


def test_expressions_above_floor(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Veřejné i soukromé řádky a součty odpovídají ručnímu orákulu T2."""
    paths = _inputs(tmp_path, _floor_notes())
    caplog.clear()
    with caplog.at_level(logging.INFO):
        assert (
            unlinked_expressions.run(paths=paths, environ={}, revision=fixed_revision)
            is ExitCode.OK
        )
    assert _rows(paths.expressions) == PUBLIC_ROWS
    assert _rows(paths.all_expressions) == ALL_ROWS
    manifest = json.loads(paths.manifest.read_text(encoding="utf-8"))
    assert manifest["notes"] == 11
    assert manifest["minimum_notes"] == 10
    assert manifest["links"] == {
        "problem": {"linked": 11, "unlinked": 20},
        "test": {"linked": 0, "unlinked": 10},
        "treatment": {"linked": 0, "unlinked": 10},
    }
    for kind in ("problem", "test", "treatment"):
        assert (
            sum(row[3] for row in _rows(paths.all_expressions) if row[0] == kind)
            == manifest["links"][kind]["unlinked"]
        )
    for field, path in {
        "all_expressions_sha256": paths.all_expressions,
        "expressions_sha256": paths.expressions,
        "mentions_sha256": paths.mentions,
        "cohort_sha256": paths.cohort,
        "slots_manifest_sha256": paths.slots_manifest,
    }.items():
        assert manifest[field] == file_sha256(path)
    assert manifest["configs_sha256"] == {
        key: file_sha256(getattr(paths, key)) for key in ("terms", "candidates")
    }
    assert "11 zpráv, 2 zveřejněných výrazů" in caplog.text
    assert not any(
        text in caplog.text.lower() for text in ("xyzzy", "plugh", "synthetic-note-")
    )


def test_order_is_deterministic() -> None:
    """DF má přednost před abecedou a typ určuje vnější pořadí T3."""
    counts = ExpressionCounts()
    for i in range(9):
        counts.add(
            [
                (MentionType.PROBLEM, text)
                for text, notes in (("b", 2), ("a", 2), ("c", 3))
                if i < notes
            ]
            + [(MentionType.TEST, "z")]
        )
    assert list(counts.frequencies()) == [
        ("problem", "c", 3, 3),
        ("problem", "a", 2, 2),
        ("problem", "b", 2, 2),
        ("test", "z", 9, 9),
    ]


@pytest.mark.parametrize(
    ("source", "field", "config"),
    [
        ("mentions", "cohort_sha256", None),
        ("mentions", "mentions_sha256", None),
        ("slots", "cohort_sha256", None),
        ("slots", "mentions_sha256", None),
        ("slots", "configs_sha256", "terms"),
        ("slots", "configs_sha256", "candidates"),
        ("slots", "links", None),
    ],
)
def test_foreign_inputs_refused(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    source: str,
    field: str,
    config: str | None,
) -> None:
    """Poškození jediného pole zastaví zápis a hláška neprozradí text T4."""
    paths = _inputs(tmp_path, _floor_notes())
    path = paths.mentions_manifest if source == "mentions" else paths.slots_manifest
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if config is not None:
        manifest[field][config] = "f" * 64
    elif field == "links":
        manifest[field]["problem"]["unlinked"] += 1
    else:
        manifest[field] = "f" * 64
    path.write_text(json.dumps(manifest), encoding="utf-8")
    caplog.clear()
    assert (
        unlinked_expressions.run(paths=paths, environ={}, revision=fixed_revision)
        is ExitCode.REFUSED
    )
    assert field in caplog.text
    assert (
        "Manifest nálezů" if source == "mentions" else "Manifest extrakce"
    ) in caplog.text
    for other in {"cohort_sha256", "mentions_sha256", "configs_sha256", "links"} - {
        field
    }:
        assert other not in caplog.text
    assert not any(
        text in caplog.text.lower()
        for text in ("xyzzy", "plugh", "pneumonia", "synthetic-note-")
    )
    assert not any(
        path.exists()
        for path in (paths.all_expressions, paths.expressions, paths.manifest)
    )


def test_share_floor_applies_to_run(tmp_path: Path) -> None:
    """Při 1001 zprávách rozhoduje procento, nikoli jen deset T7."""
    paths = _inputs(
        tmp_path,
        [
            [(MentionType.PROBLEM, "xyzzy sign")] * (i < 11)
            + [(MentionType.PROBLEM, "plugh")] * (i < 10)
            for i in range(1001)
        ],
    )
    assert (
        unlinked_expressions.run(paths=paths, environ={}, revision=fixed_revision)
        is ExitCode.OK
    )
    assert _rows(paths.expressions) == [("problem", "xyzzy sign", 11, 11)]
    assert _rows(paths.all_expressions) == [
        ("problem", "xyzzy sign", 11, 11),
        ("problem", "plugh", 10, 10),
    ]
    assert json.loads(paths.manifest.read_text(encoding="utf-8"))["minimum_notes"] == 11


def test_contract_fixture(tmp_path: Path) -> None:
    """Fixture pro R přesně odpovídá schématu a řádkům zapisovače T5."""
    path = tmp_path / "contract.parquet"
    ParquetUnlinkedExpressions(path).write(CONTRACT_ROWS)
    assert pq.read_table(path).equals(pq.read_table(FIXTURE), check_metadata=True)


@pytest.mark.parametrize(
    ("row", "message"),
    [
        (
            ExpressionFrequency(
                MentionType.PROBLEM,
                "plugh",
                "xyzzy",  # ty: ignore[invalid-argument-type]
                1,
            ),
            "Tabulku výrazů nelze zapsat: ArrowInvalid.",
        ),
        (
            ExpressionFrequency(MentionType.PROBLEM, "xyzzy\ud800", 1, 1),
            "Tabulku výrazů nelze zapsat: UnicodeEncodeError.",
        ),
    ],
)
def test_failed_write_masks_expression(
    tmp_path: Path, row: ExpressionFrequency, message: str
) -> None:
    """Chyba zápisu neprozradí výraz ani původní příčinu."""
    with pytest.raises(InvalidInputError) as caught:
        ParquetUnlinkedExpressions(tmp_path / "expressions.parquet").write([row])
    assert str(caught.value) == message
    assert caught.value.__cause__ is None


def _rows(path: Path) -> list[tuple[str, str, int, int]]:
    return [
        (row["mention_type"], row["expression"], row["notes"], row["mentions"])
        for row in pq.read_table(path).to_pylist()
    ]


def _floor_notes() -> list[list[tuple[MentionType, str]]]:
    notes = []
    for i in range(11):
        expressions = [(MentionType.PROBLEM, "pneumonia")]
        if i < 10:
            expressions.extend([
                (MentionType.PROBLEM, "Xyzzy-sign" if i < 5 else "xyzzy  sign"),
                (MentionType.TEST, "plugh"),
                (MentionType.TREATMENT, "-"),
            ])
        if i == 5:
            expressions.append((MentionType.PROBLEM, "xyzzy  sign"))
        if i < 9:
            expressions.append((MentionType.PROBLEM, "plugh"))
        notes.append(expressions)
    return notes


def _inputs(
    root: Path, expressions: Sequence[Sequence[tuple[MentionType, str]]]
) -> unlinked_expressions.UnlinkedExpressionsPaths:
    extraction = replace(
        extraction_paths(root),
        mentions=root / "mentions.parquet",
        mentions_manifest=root / "mentions.json",
    )
    texts = []
    tagged = []
    for i, rows in enumerate(expressions):
        text = ""
        mentions = []
        for kind, expression in rows:
            if text:
                text += " and "
            start = len(text)
            text += expression
            mentions.append(ModelMention(MentionSpan(start, len(text)), kind))
        note_id = f"synthetic-note-{i:04d}"
        texts.append((note_id, text))
        tagged.append(NoteMentions(note_id, tuple(mentions)))
    NoteTextTable(extraction.cohort).write(texts)
    assert extraction.mentions is not None
    assert extraction.mentions_manifest is not None
    ParquetNoteMentions(extraction.mentions).write(tagged)
    JsonModelFile(extraction.mentions_manifest).write(
        MentionManifest(
            mentions_sha256=file_sha256(extraction.mentions),
            cohort_sha256=file_sha256(extraction.cohort),
            config_sha256="0" * 64,
            model=MODEL,
            sentences=SENTENCES,
            environment=ENVIRONMENT,
            notes=len(texts),
            shards=1,
            counts={},
        )
    )
    assert (
        entity_extraction.run(paths=extraction, environ={}, revision=fixed_revision)
        is ExitCode.OK
    )
    return unlinked_expressions.UnlinkedExpressionsPaths(
        cohort=extraction.cohort,
        mentions=extraction.mentions,
        mentions_manifest=extraction.mentions_manifest,
        slots_manifest=extraction.manifest,
        terms=extraction.terms,
        candidates=extraction.candidates,
        all_expressions=root / "all.parquet",
        expressions=root / "public.parquet",
        manifest=root / "public.json",
    )
