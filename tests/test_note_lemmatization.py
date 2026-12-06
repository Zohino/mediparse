"""Lemmatizace zachová identitu, pořadí a nezávisí na počtu dílů."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import pytest

from mediparse.application.note_lemmatization import LemmaAssembly, ShardLemmatization
from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.input_note import InputNote
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.language import Language
from mediparse.domain.lemmatization import LemmatizationManifest, Shard
from mediparse.infrastructure.file_digest import FileArtifact
from mediparse.infrastructure.json_file import JsonModelFile
from mediparse.infrastructure.note_table import ParquetNoteTable
from mediparse.infrastructure.package_versions import InstalledEnvironment
from tests.support import fixed_revision

if TYPE_CHECKING:
    from pathlib import Path


@dataclass(frozen=True)
class UppercaseLemmatizer:
    """Nezávislé orákulum transformace textu."""

    @staticmethod
    def lemmatize(text: str) -> str:
        """Vrátí text velkými písmeny.

        Returns:
            Transformovaný text.
        """
        return text.upper()


@pytest.fixture
def notes() -> tuple[InputNote, ...]:
    """Pět zkonstruovaných zpráv s různými labely.

    Returns:
        Syntetická kohorta pro ruční očekávání.
    """
    return tuple(
        InputNote(f"{i}-DS-1", i, Language.EN, f"text {i}", frozenset({diagnosis}))
        for i, diagnosis in enumerate(Diagnosis, 1)
    )


def assemble(
    root: Path, notes: tuple[InputNote, ...], count: int, *, missing: bool = False
) -> LemmaAssembly:
    """Připraví díly a složení nad skutečnými soubory.

    Returns:
        Složený use case s připravenými vstupy.
    """
    cohort = ParquetNoteTable(root / "cohort.parquet", batch_size=1024)
    cohort.write(notes)
    parts = tuple(
        ParquetNoteTable(root / f"part-{i}.parquet") for i in range(1, count + 1)
    )
    for i, part in enumerate(parts, 1):
        ShardLemmatization(
            Language.EN,
            Shard(index=i, count=count),
            cohort,
            UppercaseLemmatizer(),
            part,
        ).run()
    tagger = root / "model.tagger"
    tagger.write_bytes(b"test tagger")
    return LemmaAssembly(
        language=Language.EN,
        cohort=cohort,
        parts=parts[:-1] if missing else parts,
        sink=ParquetNoteTable(root / "lemmas.parquet", batch_size=1024),
        source_file=FileArtifact(cohort.path),
        corpus_file=FileArtifact(root / "lemmas.parquet"),
        tagger=FileArtifact(tagger),
        tagger_name="pinned.tagger",
        lowercase=True,
        tag_negation=False,
        environment=InstalledEnvironment(("python",), fixed_revision),
        manifest=JsonModelFile(root / "manifest.json"),
    )


@pytest.mark.parametrize(("total", "counts"), [(5, (1, 3)), (2500, (1, 7))])
def test_shards_then_assembly_equal_whole_table(
    tmp_path: Path, notes: tuple[InputNote, ...], total: int, counts: tuple[int, int]
) -> None:
    """Složení přes pevné dávky má stejné zprávy i bajty při různém počtu dílů."""
    notes = tuple(
        replace(
            notes[i % len(notes)], note_id=f"1-DS-{i}", subject_id=1, text=f"text {i}"
        )
        for i in range(total)
    )
    hashes = []
    for count in counts:
        assembly = assemble(tmp_path / str(count), notes, count)
        assembly.run()
        output = ParquetNoteTable(tmp_path / str(count) / "lemmas.parquet").read()
        assert [(n.note_id, n.subject_id, n.language, n.labels) for n in output] == [
            (n.note_id, n.subject_id, n.language, n.labels) for n in notes
        ]
        assert [n.text for n in output] == [n.text.upper() for n in notes]
        hashes.append(
            hashlib.sha256(
                (tmp_path / str(count) / "lemmas.parquet").read_bytes()
            ).hexdigest()
        )
    assert hashes[0] == hashes[1]


def test_manifest_records_hashes_and_counts(
    tmp_path: Path, notes: tuple[InputNote, ...], caplog: pytest.LogCaptureFixture
) -> None:
    """Manifest obsahuje nezávisle vypočtené otisky a ruční počty."""
    caplog.set_level(logging.INFO)
    assemble(tmp_path, notes, 3).run()
    manifest = LemmatizationManifest.model_validate_json(
        (tmp_path / "manifest.json").read_bytes()
    )
    assert (
        manifest.source_sha256
        == hashlib.sha256((tmp_path / "cohort.parquet").read_bytes()).hexdigest()
    )
    assert (
        manifest.corpus_sha256
        == hashlib.sha256((tmp_path / "lemmas.parquet").read_bytes()).hexdigest()
    )
    assert manifest.tagger_sha256 == hashlib.sha256(b"test tagger").hexdigest()
    assert manifest.tagger == "pinned.tagger"
    assert manifest.lowercase is True
    assert manifest.tag_negation is False
    assert manifest.notes == 5
    assert manifest.shards == 3
    assert caplog.messages == [
        "Díl 1 z 3: zlemmatizováno 1 zpráv jazyka en.",
        "Díl 2 z 3: zlemmatizováno 2 zpráv jazyka en.",
        "Díl 3 z 3: zlemmatizováno 2 zpráv jazyka en.",
        "Složeno 5 zpráv jazyka en z 3 dílů.",
    ]


def test_assembly_rejects_missing_part(
    tmp_path: Path, notes: tuple[InputNote, ...]
) -> None:
    """Dva ze tří dílů nesmějí vytvořit manifest."""
    assembly = assemble(tmp_path, notes, 3, missing=True)
    with pytest.raises(
        InvalidInputError,
        match="Počet zpráv složených dílů neodpovídá neprázdné kohortě",
    ):
        assembly.run()
    assert not (tmp_path / "manifest.json").exists()


def test_rejects_note_in_other_language(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Odmítnutí cizího jazyka nezveřejní identifikátor zprávy."""
    note = InputNote(
        "98765432-DS-1", 98765432, Language.CS, "syntetická věta", frozenset()
    )
    source = ParquetNoteTable(tmp_path / "cohort.parquet")
    source.write([note])
    caplog.set_level(logging.DEBUG)
    ShardLemmatization(
        Language.CS,
        Shard(index=1, count=1),
        source,
        UppercaseLemmatizer(),
        ParquetNoteTable(tmp_path / "valid.parquet"),
    ).run()
    with pytest.raises(
        InvalidInputError, match=r"zprávu v jazyce cs.*jazyk en"
    ) as error:
        ShardLemmatization(
            Language.EN,
            Shard(index=1, count=1),
            source,
            UppercaseLemmatizer(),
            ParquetNoteTable(tmp_path / "part.parquet"),
        ).run()
    assert caplog.records
    assert note.note_id not in str(error.value) + caplog.text
    assert (
        str(error.value)
        == "Tabulka obsahuje zprávu v jazyce cs, krok lemmatizuje jazyk en."
    )


def test_assembly_rejects_empty_cohort(tmp_path: Path) -> None:
    """Prázdná kohorta nezaloží manifest s nulovým počtem zpráv."""
    assembly = assemble(tmp_path, (), 1)
    with pytest.raises(
        InvalidInputError,
        match="Počet zpráv složených dílů neodpovídá neprázdné kohortě",
    ):
        assembly.run()
    assert not (tmp_path / "manifest.json").exists()


def test_assembly_accepts_single_note(
    tmp_path: Path, notes: tuple[InputNote, ...]
) -> None:
    """Dolní hranice neprázdné kohorty dovoluje jedinou zprávu v jednom dílu."""
    assemble(tmp_path, notes[:1], 1).run()
    manifest = LemmatizationManifest.model_validate_json(
        (tmp_path / "manifest.json").read_bytes()
    )
    assert manifest.notes == 1
