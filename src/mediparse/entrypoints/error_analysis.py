"""Vstupní bod rozboru klasifikace podle zmínek a variant názvů."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from mediparse.application.error_analysis import ErrorAnalysis
from mediparse.domain.classification_errors import DiagnosisMentions
from mediparse.domain.gazetteer_search import GazetteerSearch
from mediparse.entrypoints.cli import configure_logging, refusing_invalid_input
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.entrypoints.predicted_rows import predicted_rows
from mediparse.infrastructure.assertion_rules_file import load_assertion_rules
from mediparse.infrastructure.classification_errors_table import (
    ParquetMentionCounts,
    ParquetMisclassifications,
    ParquetVariantCounts,
)
from mediparse.infrastructure.data_access_guard import check_inputs_access
from mediparse.infrastructure.diagnosis_candidates_file import load_diagnosis_variants
from mediparse.infrastructure.file_digest import FileArtifact
from mediparse.infrastructure.gazetteer_file import load_gazetteer
from mediparse.infrastructure.json_file import JsonModelFile
from mediparse.infrastructure.note_table import ParquetNoteTable
from mediparse.infrastructure.package_versions import InstalledEnvironment
from mediparse.infrastructure.section_lexicon_config import load_section_lexicon
from mediparse.infrastructure.source_revision import revision_source

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from mediparse.domain.environment import SourceRevision


@dataclass(frozen=True, kw_only=True)
class ErrorAnalysisPaths:
    """Predikce, configy a veřejné i soukromé výstupy rozboru."""

    predictions: tuple[Path, ...]
    metrics: tuple[Path, ...]
    evaluations: tuple[Path, ...]
    folds: int
    cohort: Path
    terms: Path
    candidates: Path
    lexicon: Path
    assertion: Path
    mentions: Path
    variants: Path
    examples: Path
    manifest: Path


def main(*, paths: ErrorAnalysisPaths, log: Path) -> ExitCode:
    """Nastaví logování a spustí rozbor.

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
    paths: ErrorAnalysisPaths,
    environ: Mapping[str, str],
    revision: Callable[[], SourceRevision],
) -> ExitCode:
    """Ověří přístup k datům a složí adaptéry rozboru.

    Returns:
        OK po zápisu; REFUSED pro neplatné vstupy nebo zakázaný přístup.
    """
    check_inputs_access(environ, (*paths.predictions, paths.cohort))
    gazetteer = load_gazetteer(paths.terms, paths.candidates)
    ErrorAnalysis(
        rows=predicted_rows(
            predictions=paths.predictions,
            metrics=paths.metrics,
            evaluations=paths.evaluations,
            folds=paths.folds,
        ),
        notes=ParquetNoteTable(paths.cohort),
        cohort_file=FileArtifact(paths.cohort),
        finder=GazetteerSearch(gazetteer),
        mentions=DiagnosisMentions(
            gazetteer=gazetteer,
            lexicon=load_section_lexicon(paths.lexicon),
            assertion=load_assertion_rules(paths.assertion),
        ),
        variants=load_diagnosis_variants(paths.candidates),
        configs={
            key: FileArtifact(getattr(paths, key))
            for key in ("terms", "candidates", "lexicon", "assertion")
        },
        mention_sink=ParquetMentionCounts(paths.mentions),
        variant_sink=ParquetVariantCounts(paths.variants),
        example_sink=ParquetMisclassifications(paths.examples),
        mention_file=FileArtifact(paths.mentions),
        variant_file=FileArtifact(paths.variants),
        example_file=FileArtifact(paths.examples),
        environment=InstalledEnvironment(
            ("python", "pyarrow", "pydantic", "snakemake"), revision
        ),
        manifest=JsonModelFile(paths.manifest),
    ).run()
    return ExitCode.OK
