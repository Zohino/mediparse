"""Agregace pilotu překladu; nad MIMIC spouští jen uživatel.

Spuštění z kořene repa: pixi run --frozen mediparse-translation-pilot
translation_window resources/mimic/translation/window/total
resources/mimic/translation/window/input --source resources/mimic/translation/pilot/en.parquet
Hlavní tabulka, druhá tabulka <jméno>_defects.parquet a manifest se uloží do pilot/ pod --results (results).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Final

import typer

from mediparse.application.translation_pilot_aggregation import (
    TranslationPilotAggregation,
)
from mediparse.entrypoints.cli import (
    ResultsOption,
    command,
    configure_logging,
    invoke,
    refusing_invalid_input,
)
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.infrastructure.data_access_guard import check_inputs_access
from mediparse.infrastructure.file_digest import FileArtifact
from mediparse.infrastructure.json_file import JsonModelFile
from mediparse.infrastructure.note_texts_parquet import NoteTextTable
from mediparse.infrastructure.package_versions import InstalledEnvironment
from mediparse.infrastructure.repository_layout import RESULTS_ROOT, TRANSLATION_ROOT
from mediparse.infrastructure.source_revision import revision_source
from mediparse.infrastructure.translation_pilot_table import (
    DEFECT_SCHEMA,
    PILOT_SCHEMA,
    ParquetTranslationPilotTable,
)
from mediparse.infrastructure.translation_pilot_workdir import (
    FilePilotWorkdirs,
)
from mediparse.infrastructure.translation_script import load_translation
from mediparse.infrastructure.translation_workdir import REQUESTS_NAME

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from mediparse.domain.environment import SourceRevision

PACKAGES: Final = ("python", "pyarrow", "pydantic", "lingua-language-detector")


def main() -> ExitCode:
    """Načte cesty pracovních adresářů a nastaví logování.

    Returns:
        Návratový kód agregátoru.
    """
    configure_logging()
    return invoke(_command, description=__doc__)


@command
def _command(
    name: str,
    workdirs: Annotated[
        list[Path],
        typer.Argument(help="První adresář je výchozí variantou párového posunu."),
    ],
    *,
    source: Annotated[Path, typer.Option()],
    results: ResultsOption = RESULTS_ROOT,
) -> ExitCode:
    """Předá pracovní adresáře a konvenční veřejné výstupy.

    Returns:
        Návratový kód agregátoru.
    """
    return run(
        workdirs=workdirs,
        source=source,
        translation=TRANSLATION_ROOT,
        out=results / "pilot" / f"{name}.parquet",
        defects=results / "pilot" / f"{name}_defects.parquet",
        manifest=results / "pilot" / f"{name}_manifest.json",
        environ=os.environ,
        revision=revision_source(os.environ, Path.cwd()),
    )


# Cesty, prostředí a poskytovatel revize jsou nezávislé vstupy composition rootu.
@refusing_invalid_input
def run(  # ruff: ignore[too-many-arguments]
    *,
    workdirs: Sequence[Path],
    source: Path,
    translation: Path,
    out: Path,
    defects: Path,
    manifest: Path,
    environ: Mapping[str, str],
    revision: Callable[[], SourceRevision],
) -> ExitCode:
    """Ověří přístup a pilot, zapíše veřejné agregáty a jejich manifest.

    Returns:
        OK po zápisu, REFUSED pro neplatný pilot, nečitelnou revizi nebo zakázaný přístup.
    """
    check_inputs_access(
        environ,
        [*(workdir / REQUESTS_NAME for workdir in workdirs), source],
    )
    TranslationPilotAggregation(
        workdirs=FilePilotWorkdirs(
            workdirs, NoteTextTable(source), load_translation(translation)
        ),
        table=ParquetTranslationPilotTable(out, PILOT_SCHEMA),
        defects=ParquetTranslationPilotTable(defects, DEFECT_SCHEMA),
        defects_results=FileArtifact(defects),
        results=FileArtifact(out),
        environment=InstalledEnvironment(PACKAGES, revision),
        manifest=JsonModelFile(manifest),
    ).run()
    return ExitCode.OK
