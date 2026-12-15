"""Vstupní bod sestavení strukturované reference extrakce."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

from mediparse.application.extraction_reference import ExtractionReferenceRun
from mediparse.entrypoints.cli import configure_logging, refusing_invalid_input
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.infrastructure.data_access_guard import check_inputs_access
from mediparse.infrastructure.duckdb_reference import DuckDbReference
from mediparse.infrastructure.file_digest import FileArtifact, LoadedFile
from mediparse.infrastructure.json_file import JsonModelFile
from mediparse.infrastructure.package_versions import InstalledEnvironment
from mediparse.infrastructure.reference_rules_file import (
    ICD_FILES,
    load_reference_rules,
)
from mediparse.infrastructure.source_revision import revision_source
from mediparse.infrastructure.table_provenance import VerifiedTables

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from mediparse.domain.environment import SourceRevision


@dataclass(frozen=True, kw_only=True)
class ExtractionReferencePaths:
    """Cesty vstupů a výstupů reference extrakce."""

    cohort: Path
    discharge: Path
    diagnoses: Path
    procedures: Path
    prescriptions: Path
    candidates: Path
    terms: Path
    icd: Path
    reference: Path
    manifest: Path


def main(*, paths: ExtractionReferencePaths, log: Path) -> ExitCode:
    """Nastaví log kroku a spustí referenci.

    Returns:
        Návratový kód kroku.
    """
    configure_logging(log)
    return run(
        paths=paths,
        environ=os.environ,
        revision=revision_source(os.environ, Path.cwd()),
    )


@refusing_invalid_input
def run(
    *,
    paths: ExtractionReferencePaths,
    environ: Mapping[str, str],
    revision: Callable[[], SourceRevision],
) -> ExitCode:
    """Ověří stráž dat a složí use case reference.

    Returns:
        OK po zápisu; REFUSED pro chybějící nebo neplatné vstupy.
    """
    tables = {
        "discharge": paths.discharge,
        "diagnoses_icd": paths.diagnoses,
        "procedures_icd": paths.procedures,
        "prescriptions": paths.prescriptions,
    }
    check_inputs_access(environ, (paths.cohort, *tables.values()))
    ExtractionReferenceRun(
        rules=LoadedFile(
            paths.terms,
            partial(load_reference_rules, candidates=paths.candidates, icd=paths.icd),
        ),
        candidates=FileArtifact(paths.candidates),
        icd={name: FileArtifact(paths.icd / name) for name in ICD_FILES},
        cohort=FileArtifact(paths.cohort),
        tables=VerifiedTables(tables),
        environment=InstalledEnvironment(
            ("python", "duckdb", "pyarrow", "pydantic"), revision
        ),
        source=DuckDbReference(
            cohort=paths.cohort,
            discharge=paths.discharge,
            diagnoses=paths.diagnoses,
            procedures=paths.procedures,
            prescriptions=paths.prescriptions,
            out=paths.reference,
        ),
        reference=FileArtifact(paths.reference),
        manifest=JsonModelFile(paths.manifest),
    ).run()
    return ExitCode.OK
