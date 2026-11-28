"""Agregace pilotu překladu; nad MIMIC spouští jen uživatel.

pixi run --frozen mediparse-translation-pilot
--workdirs resources/mimic/translation/pilot/b25 resources/mimic/translation/pilot/b256
--out results/pilot/translation_pilot.parquet
--manifest results/pilot/translation_pilot_manifest.json
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import TYPE_CHECKING

from mediparse.domain.environment import Environment
from mediparse.domain.run_manifest import TranslationPilotManifest
from mediparse.domain.translation_pilot import pilot_rows
from mediparse.entrypoints.cli import configure_logging, refusing_invalid_input
from mediparse.entrypoints.exit_code import ExitCode
from mediparse.infrastructure.data_access_guard import check_inputs_access
from mediparse.infrastructure.file_digest import file_sha256
from mediparse.infrastructure.json_file import write_model
from mediparse.infrastructure.package_versions import installed_versions
from mediparse.infrastructure.source_revision import revision_source
from mediparse.infrastructure.translation_pilot_table import write_pilot_table
from mediparse.infrastructure.translation_pilot_workdir import (
    REQUESTS_NAME,
    read_pilot_workdir,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from mediparse.domain.environment import SourceRevision


def main() -> ExitCode:
    """Načte cesty pracovních adresářů a nastaví logování.

    Returns:
        Návratový kód agregátoru.
    """
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdirs", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    return run(
        workdirs=args.workdirs,
        out=args.out,
        manifest=args.manifest,
        environ=os.environ,
        revision=revision_source(os.environ, Path.cwd()),
    )


@refusing_invalid_input
def run(
    *,
    workdirs: Sequence[Path],
    out: Path,
    manifest: Path,
    environ: Mapping[str, str],
    revision: Callable[[], SourceRevision],
) -> ExitCode:
    """Ověří přístup a pilot, zapíše veřejné agregáty a jejich manifest.

    Returns:
        OK po zápisu, REFUSED pro neplatný pilot nebo zakázaný přístup.
    """
    check_inputs_access(environ, [workdir / REQUESTS_NAME for workdir in workdirs])
    inputs = [read_pilot_workdir(workdir) for workdir in workdirs]
    rows = pilot_rows(inputs)
    write_pilot_table(out, rows)
    first = inputs[0]
    write_model(
        manifest,
        TranslationPilotManifest(
            requests_sha256=first.requests_sha256,
            model=first.model,
            revision=first.revision,
            window=first.window,
            translation_runs=tuple(run for workdir in inputs for run in workdir.runs),
            results_sha256=file_sha256(out),
            environment=Environment(
                packages=installed_versions(("python", "pyarrow", "pydantic")),
                source=revision(),
            ),
        ),
    )
    return ExitCode.OK
