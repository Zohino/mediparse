"""Vstupní bod evaluace cest extrakce proti tabulkám."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

from mediparse.application.extraction_evaluation import (
    ExtractionEvaluationRun,
    MethodSlots,
)
from mediparse.domain.extraction_reference import ReferenceManifest
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.note_slots import SlotManifest
from mediparse.entrypoints.cli import configure_logging, refusing_invalid_input
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.infrastructure.data_access_guard import check_inputs_access
from mediparse.infrastructure.duckdb_extracted_pairs import DuckDbExtractedPairs
from mediparse.infrastructure.extraction_config import (
    load_entity_selection,
    load_extraction_categories,
)
from mediparse.infrastructure.extraction_evaluation_table import (
    ParquetExtractionEntities,
    ParquetExtractionOverlaps,
    ParquetExtractionSummary,
)
from mediparse.infrastructure.file_digest import FileArtifact, LoadedFile
from mediparse.infrastructure.input_file import parse_file
from mediparse.infrastructure.json_file import JsonModelFile
from mediparse.infrastructure.package_versions import InstalledEnvironment
from mediparse.infrastructure.section_lexicon_config import load_section_lexicon
from mediparse.infrastructure.source_revision import revision_source

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from mediparse.domain.environment import SourceRevision


@dataclass(frozen=True, kw_only=True)
class ExtractionEvaluationPaths:
    """Cesty extrakčních tabulek, jejich původu a veřejných výstupů."""

    methods: tuple[str, ...]
    slots: tuple[Path, ...]
    reference: Path
    slots_manifests: tuple[Path, ...]
    discharge: Path
    diagnoses: Path
    reference_manifest: Path
    lexicon: Path
    categories: Path
    selection: Path
    summary: Path
    entities: Path
    overlaps: Path
    manifest: Path


def main(*, paths: ExtractionEvaluationPaths, log: Path) -> ExitCode:
    """Nastaví log a spustí měření.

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
    paths: ExtractionEvaluationPaths,
    environ: Mapping[str, str],
    revision: Callable[[], SourceRevision],
) -> ExitCode:
    """Ověří přístup k tabulkám a složí adaptéry měření.

    Returns:
        OK po zápisu; REFUSED pro neplatný vstup.

    Raises:
        InvalidInputError: Seznamy cest mají různé délky nebo duplicitní jména.
    """
    if not len(paths.methods) == len(paths.slots) == len(paths.slots_manifests):
        msg = "methods, slots a slots_manifests musí mít stejnou délku."
        raise InvalidInputError(msg)
    if len(set(paths.methods)) != len(paths.methods):
        msg = "methods obsahuje duplicitní cesty."
        raise InvalidInputError(msg)
    check_inputs_access(
        environ, (*paths.slots, paths.reference, paths.discharge, paths.diagnoses)
    )
    lexicon = load_section_lexicon(paths.lexicon)
    ExtractionEvaluationRun(
        methods={
            method: MethodSlots(
                FileArtifact(slots),
                LoadedFile(
                    manifest,
                    partial(parse_file, parse=SlotManifest.model_validate_json),
                ),
            )
            for method, slots, manifest in zip(
                paths.methods, paths.slots, paths.slots_manifests, strict=True
            )
        },
        reference=FileArtifact(paths.reference),
        discharge=FileArtifact(paths.discharge),
        diagnoses=FileArtifact(paths.diagnoses),
        reference_manifest=LoadedFile(
            paths.reference_manifest,
            partial(parse_file, parse=ReferenceManifest.model_validate_json),
        ),
        lexicon=FileArtifact(paths.lexicon),
        categories=LoadedFile(
            paths.categories, partial(load_extraction_categories, lexicon=lexicon)
        ),
        selection=LoadedFile(paths.selection, load_entity_selection),
        pairs=DuckDbExtractedPairs(
            dict(zip(paths.methods, paths.slots, strict=True)),
            paths.reference,
            paths.discharge,
            paths.diagnoses,
            load_extraction_categories(paths.categories, lexicon).verified,
        ),
        summary=ParquetExtractionSummary(paths.summary),
        entities=ParquetExtractionEntities(paths.entities),
        overlaps=ParquetExtractionOverlaps(paths.overlaps),
        environment=InstalledEnvironment(
            ("python", "duckdb", "pyarrow", "pydantic"), revision
        ),
        manifest=JsonModelFile(paths.manifest),
    ).run()
    return ExitCode.OK
