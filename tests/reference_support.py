"""Veřejné vstupy a pravidla reference pro testy."""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

from mediparse.infrastructure.parquet_file import write_string_table
from mediparse.infrastructure.reference_rules_file import load_reference_rules
from mediparse.infrastructure.table_provenance import write_table_provenance
from tests.support import (
    REPOSITORY,
    REPOSITORY_DIAGNOSIS_CANDIDATES,
    REPOSITORY_EXTRACTION_TERMS,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from mediparse.domain.extraction_reference import ReferenceRules

ICD = REPOSITORY / "resources/icd"
FIXTURES = REPOSITORY / "tests/fixtures/extraction_reference"


def reference_rules() -> ReferenceRules:
    """Složí pravidla z veřejných map v repu.

    Returns:
        Pravidla všech kandidátů.
    """
    return load_reference_rules(
        REPOSITORY_EXTRACTION_TERMS,
        candidates=REPOSITORY_DIAGNOSIS_CANDIDATES,
        icd=ICD,
    )


def write_source_table(
    path: Path, columns: tuple[str, ...], rows: Sequence[Mapping[str, str | None]]
) -> None:
    """Zapíše syntetickou tabulku se správným otiskem jejího zdroje."""
    write_string_table(path, columns, rows)
    write_table_provenance(
        path,
        source="https://mediparse.invalid/synthetic/table",
        source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
