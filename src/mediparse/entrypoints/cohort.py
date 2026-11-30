"""Vstupní bod kroku Snakemake ``build_cohort``: kohorta zpráv se štítky pětice a její manifest.

Cesty určuje pravidlo; skript workflow jen rozbalí objekt ``snakemake`` a zavolá
``main``. Diagnóza pod deset pozitivních nebo negativních zpráv a prázdná kohorta
ukončí krok kódem REFUSED dřív, než vznikne soubor kohorty nebo manifest.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

from mediparse.application.cohort_run import CohortRun
from mediparse.entrypoints.cli import configure_logging, refusing_invalid_input
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.infrastructure.data_access_guard import check_inputs_access
from mediparse.infrastructure.diagnosis_candidates_file import load_diagnosis_codes
from mediparse.infrastructure.duckdb_cohort import DuckDbCohortSources
from mediparse.infrastructure.file_digest import FileArtifact, LoadedFile
from mediparse.infrastructure.input_corpus_rule import load_input_corpus_rule
from mediparse.infrastructure.json_file import JsonModelFile
from mediparse.infrastructure.package_versions import InstalledEnvironment
from mediparse.infrastructure.source_revision import revision_source
from mediparse.infrastructure.table_provenance import VerifiedTables

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from mediparse.domain.environment import SourceRevision

PACKAGES: Final = ("python", "duckdb", "pyarrow", "pydantic")


@dataclass(frozen=True, kw_only=True)
class CohortPaths:
    """Vstupní a výstupní cesty tvorby kohorty."""

    discharge: Path
    diagnoses: Path
    candidates: Path
    corpus_rule: Path
    cohort: Path
    manifest: Path


def main(*, paths: CohortPaths, log: Path) -> ExitCode:
    """Krok pravidla: diagnostika do souboru logu pravidla.

    Returns:
        Návratový kód kroku.
    """
    configure_logging(log)
    return run(
        environ=os.environ,
        paths=paths,
        revision=revision_source(os.environ, Path.cwd()),
    )


@refusing_invalid_input
def run(
    *,
    environ: Mapping[str, str],
    paths: CohortPaths,
    revision: Callable[[], SourceRevision],
) -> ExitCode:
    """Složí use case z tabulek, configu a adaptéru DuckDB a zapíše kohortu s manifestem.

    Returns:
        OK po zápisu kohorty a manifestu; REFUSED pro chybějící nebo neplatný vstup,
        nečitelnou revizi zdroje, diagnózu pod deset zpráv, prázdnou kohortu
        a pro neoznačená data v prostředí, které nesmí číst MIMIC.
    """
    check_inputs_access(environ, (paths.discharge, paths.diagnoses))
    CohortRun(
        codes=LoadedFile(paths.candidates, load_diagnosis_codes),
        rule=LoadedFile(paths.corpus_rule, load_input_corpus_rule),
        tables=VerifiedTables({
            "discharge": paths.discharge,
            "diagnoses_icd": paths.diagnoses,
        }),
        environment=InstalledEnvironment(PACKAGES, revision),
        sources=DuckDbCohortSources(paths.discharge, paths.diagnoses, paths.cohort),
        cohort_file=FileArtifact(paths.cohort),
        manifest=JsonModelFile(paths.manifest),
    ).run()
    return ExitCode.OK
