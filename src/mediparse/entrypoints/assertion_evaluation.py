"""Vstupní bod měření asertace proti externím anotacím."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from mediparse.application.assertion_evaluation import AssertionEvaluationRun
from mediparse.domain.assertion_evaluation import EvaluationPart
from mediparse.domain.inputs import InvalidInputError
from mediparse.entrypoints.cli import configure_logging, refusing_invalid_input
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.infrastructure.assertion_rules_file import load_assertion_rules
from mediparse.infrastructure.assessed_mentions_table import ParquetAssessedMentions
from mediparse.infrastructure.data_access_guard import check_inputs_access
from mediparse.infrastructure.ext_notes import ExtNotesFiles, load_ext_notes_config
from mediparse.infrastructure.file_digest import FileArtifact, LoadedFile
from mediparse.infrastructure.json_file import JsonModelFile
from mediparse.infrastructure.package_versions import InstalledEnvironment
from mediparse.infrastructure.patient_bootstrap import PatientF1Bootstrap
from mediparse.infrastructure.sklearn_metrics import SklearnScorer
from mediparse.infrastructure.sklearn_split import StratifiedGroupFolds
from mediparse.infrastructure.source_revision import revision_source

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from mediparse.domain.environment import SourceRevision


@dataclass(frozen=True, kw_only=True)
class AssertionEvaluationPaths:
    """Cesty externí sady, pravidel a výstupů měření."""

    notes: Path
    labels: Path
    rules: Path
    config: Path
    mentions: Path
    manifest: Path


def main(*, paths: AssertionEvaluationPaths, part: str, log: Path) -> ExitCode:
    """Nastaví log kroku a spustí měření.

    Returns:
        Návratový kód kroku.
    """
    configure_logging(log)
    return run(
        paths=paths,
        part=part,
        environ=os.environ,
        revision=revision_source(os.environ, Path.cwd()),
    )


@refusing_invalid_input
def run(
    *,
    paths: AssertionEvaluationPaths,
    part: str,
    environ: Mapping[str, str],
    revision: Callable[[], SourceRevision],
) -> ExitCode:
    """Ověří stráž dat a složí use case měření.

    Returns:
        OK po zápisu; REFUSED pro chybějící nebo neplatné vstupy.

    Raises:
        InvalidInputError: Část měření není známá.
    """
    check_inputs_access(environ, (paths.notes, paths.labels))
    try:
        selected = EvaluationPart(part)
    except ValueError:
        msg = "Část měření musí být development nebo test."
        raise InvalidInputError(msg) from None
    config = load_ext_notes_config(paths.config)
    AssertionEvaluationRun(
        part=selected,
        seed=config.seed,
        config=FileArtifact(paths.config),
        rules=LoadedFile(paths.rules, load_assertion_rules),
        corpus=ExtNotesFiles(config, paths.notes, paths.labels),
        partitioner=StratifiedGroupFolds(),
        scorer=SklearnScorer(),
        bootstrap=PatientF1Bootstrap(),
        plan=config.bootstrap,
        environment=InstalledEnvironment(
            ("python", "pydantic", "pyarrow", "scikit-learn", "numpy"), revision
        ),
        sink=ParquetAssessedMentions(paths.mentions),
        mentions=FileArtifact(paths.mentions),
        manifest=JsonModelFile(paths.manifest),
    ).run()
    return ExitCode.OK
