"""Shoda extrakce nad syntetikou a odmítnutí neplatných referencí bez úniku hodnot."""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING

import pytest

from mediparse.domain.input_note import InputNote
from mediparse.domain.language import Language
from mediparse.entrypoints import sex_extraction
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.infrastructure.note_table import ParquetNoteTable
from tests.reference_support import write_source_table
from tests.support import REPOSITORY_SECTION_HEADERS, fixed_revision

if TYPE_CHECKING:
    from pathlib import Path

    from mediparse.entrypoints.cohort import CohortPaths


def test_agreement_of_synthetic_corpus(synthetic_cohort: CohortPaths) -> None:
    """400 zpráv má shodu 1,0 a většinový podíl 223/400 podle plánů."""
    paths = sex_extraction.SexExtractionPaths(
        cohort=synthetic_cohort.cohort,
        patients=synthetic_cohort.discharge.with_name("patients.parquet"),
        lexicon=REPOSITORY_SECTION_HEADERS,
        manifest=synthetic_cohort.cohort.parent / "sex_manifest.json",
    )
    assert (
        sex_extraction.run(paths=paths, environ={}, revision=fixed_revision)
        is ExitCode.OK
    )
    manifest = json.loads(paths.manifest.read_text(encoding="utf-8"))
    assert manifest["agreement"] == {
        "notes": 400,
        "counts": {
            "female": {"female": 177, "male": 0, "missing": 0},
            "male": {"female": 0, "male": 223, "missing": 0},
        },
        "accuracy": 1.0,
        "majority_share": 0.5575,
    }
    assert (
        manifest["cohort_sha256"]
        == hashlib.sha256(paths.cohort.read_bytes()).hexdigest()
    )
    assert (
        manifest["lexicon_sha256"]
        == hashlib.sha256(paths.lexicon.read_bytes()).hexdigest()
    )
    patients_hash = hashlib.sha256(paths.patients.read_bytes()).hexdigest()
    assert manifest["sources"]["patients"] == {
        "source": "https://mediparse.invalid/synthetic/patients",
        "source_sha256": patients_hash,
        "sha256": patients_hash,
    }


@pytest.fixture
def constructed(tmp_path: Path) -> sex_extraction.SexExtractionPaths:
    """Připraví dvě konstruované zprávy dvou pacientů s odlišným polem Sex.

    Returns:
        Cesty ke kohortě a cíli souhrnu.
    """
    paths = sex_extraction.SexExtractionPaths(
        cohort=tmp_path / "cohort.parquet",
        patients=tmp_path / "patients.parquet",
        lexicon=REPOSITORY_SECTION_HEADERS,
        manifest=tmp_path / "sex_manifest.json",
    )
    ParquetNoteTable(paths.cohort).write([
        InputNote("90000001-DS-1", 90000001, Language.EN, "Sex: F", frozenset()),
        InputNote("90000002-DS-1", 90000002, Language.EN, "Sex: M", frozenset()),
    ])
    return paths


@pytest.mark.parametrize(
    ("rows", "columns", "message"),
    [
        (
            [{"subject_id": "90000001", "gender": "F"}],
            ("subject_id", "gender"),
            "Pacient zprávy chybí v tabulce patients.",
        ),
        (
            [{"subject_id": "neciselny-pacient", "gender": "F"}],
            ("subject_id", "gender"),
            "neplatného pacienta nebo pohlaví",
        ),
        (
            [{"subject_id": "90000001", "gender": "X"}],
            ("subject_id", "gender"),
            "neplatného pacienta nebo pohlaví",
        ),
        (
            [{"subject_id": "90000001", "gender": None}],
            ("subject_id", "gender"),
            "obsahuje prázdnou hodnotu",
        ),
        (
            [{"subject_id": None, "gender": "F"}],
            ("subject_id", "gender"),
            "obsahuje prázdnou hodnotu",
        ),
        (
            [
                {"subject_id": "90000001", "gender": "F"},
                {"subject_id": "90000001", "gender": "M"},
            ],
            ("subject_id", "gender"),
            "opakovaného pacienta",
        ),
        (
            [{"subject_id": "90000001"}],
            ("subject_id",),
            "neodpovídá schématu",
        ),
    ],
)
def test_invalid_reference_is_refused(
    constructed: sex_extraction.SexExtractionPaths,
    caplog: pytest.LogCaptureFixture,
    rows: list[dict[str, str | None]],
    columns: tuple[str, ...],
    message: str,
) -> None:
    """Vadná reference krok zastaví, nevytvoří manifest a neloguje hodnoty."""
    write_source_table(constructed.patients, columns, rows)
    assert (
        sex_extraction.run(paths=constructed, environ={}, revision=fixed_revision)
        is ExitCode.REFUSED
    )
    assert message in caplog.text
    assert not constructed.manifest.exists()
    for value in (
        "90000001",
        "90000002",
        "90000001-DS-1",
        "90000002-DS-1",
        "X",
        "neciselny-pacient",
    ):
        assert value not in caplog.text


def test_agreement_of_constructed_cohort(
    constructed: sex_extraction.SexExtractionPaths,
) -> None:
    """Jedna ze dvou žen má správný nález, většinový podíl je jedna."""
    write_source_table(
        constructed.patients,
        ("subject_id", "gender"),
        [
            {"subject_id": "90000001", "gender": "F"},
            {"subject_id": "90000002", "gender": "F"},
        ],
    )
    assert (
        sex_extraction.run(paths=constructed, environ={}, revision=fixed_revision)
        is ExitCode.OK
    )
    manifest = json.loads(constructed.manifest.read_text(encoding="utf-8"))
    assert manifest["agreement"] == {
        "notes": 2,
        "counts": {
            "female": {"female": 1, "male": 1, "missing": 0},
            "male": {"female": 0, "male": 0, "missing": 0},
        },
        "accuracy": 0.5,
        "majority_share": 1.0,
    }
