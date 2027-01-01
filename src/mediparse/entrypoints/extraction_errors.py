"""Vstupní bod rozboru chyb vrstev extrakce."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

from mediparse.application.entity_extraction import RuleMentions
from mediparse.application.extraction_errors import ExtractionErrorsRun
from mediparse.application.extraction_lineage import MethodSlots
from mediparse.domain.extraction_reference import ReferenceManifest
from mediparse.domain.gazetteer_search import GazetteerSearch
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.note_slots import SlotManifest
from mediparse.entrypoints.cli import configure_logging, refusing_invalid_input
from mediparse.entrypoints.entity_extraction import (
    ExtractionConfigPaths,
    config_artifacts,
    load_slot_rules,
)
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.infrastructure.data_access_guard import check_inputs_access
from mediparse.infrastructure.duckdb_extraction_errors import DuckDbExtractionErrors
from mediparse.infrastructure.extraction_errors_table import (
    ParquetErrorCues,
    ParquetErrorExpressions,
    ParquetExtractionErrors,
)
from mediparse.infrastructure.file_digest import FileArtifact, LoadedFile
from mediparse.infrastructure.input_file import parse_file
from mediparse.infrastructure.json_file import JsonModelFile
from mediparse.infrastructure.mention_evidence_table import ParquetMentionEvidence
from mediparse.infrastructure.note_texts_parquet import ParquetNoteTexts
from mediparse.infrastructure.package_versions import InstalledEnvironment
from mediparse.infrastructure.source_revision import revision_source

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from mediparse.domain.environment import SourceRevision


@dataclass(frozen=True, kw_only=True)
class ExtractionErrorsPaths(ExtractionConfigPaths):
    """Cesty vstupů, soukromých dokladů a veřejných součtů."""

    cohort: Path
    methods: tuple[str, ...]
    slots: tuple[Path, ...]
    slots_manifests: tuple[Path, ...]
    reference: Path
    reference_manifest: Path
    evidence: Path
    errors: Path
    expressions: Path
    cues: Path
    manifest: Path


def main(*, paths: ExtractionErrorsPaths, log: Path) -> ExitCode:
    """Nastaví log a spustí rozbor.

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
    paths: ExtractionErrorsPaths,
    environ: Mapping[str, str],
    revision: Callable[[], SourceRevision],
) -> ExitCode:
    """Ověří přístup k datům a složí adaptéry rozboru.

    Returns:
        OK po zápisu nebo REFUSED pro neplatné vstupy.

    Raises:
        InvalidInputError: Seznamy cest mají různé délky.
    """
    if not len(paths.methods) == len(paths.slots) == len(paths.slots_manifests):
        msg = "methods, slots a slots_manifests musí mít stejnou délku."
        raise InvalidInputError(msg)
    check_inputs_access(environ, (paths.cohort, *paths.slots, paths.reference))
    rules = load_slot_rules(paths)
    ExtractionErrorsRun(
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
        reference_manifest=LoadedFile(
            paths.reference_manifest,
            partial(parse_file, parse=ReferenceManifest.model_validate_json),
        ),
        cohort=FileArtifact(paths.cohort),
        configs=config_artifacts(paths),
        rules=rules,
        source=RuleMentions(
            ParquetNoteTexts(paths.cohort), GazetteerSearch(rules.gazetteer)
        ),
        evidence_sink=ParquetMentionEvidence(paths.evidence),
        evidence=DuckDbExtractionErrors(
            paths.evidence,
            dict(zip(paths.methods, paths.slots, strict=True)),
            paths.reference,
        ),
        errors=ParquetExtractionErrors(paths.errors),
        expressions=ParquetErrorExpressions(paths.expressions),
        cues=ParquetErrorCues(paths.cues),
        manifest=JsonModelFile(paths.manifest),
        environment=InstalledEnvironment(
            ("python", "duckdb", "pyarrow", "pydantic"), revision
        ),
    ).run()
    return ExitCode.OK
