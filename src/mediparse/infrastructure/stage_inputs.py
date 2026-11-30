"""Souborové vstupy ladění a doladění s provenancí."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from mediparse.domain.digest import Loaded
from mediparse.domain.stage_refinement import RefinementInputs
from mediparse.infrastructure.file_digest import file_sha256
from mediparse.infrastructure.matrix_manifest import load_matrix
from mediparse.infrastructure.run_manifest_file import load_stage_tuning_manifest
from mediparse.infrastructure.stage_config import (
    load_refinement_config,
    load_stage_config,
)
from mediparse.infrastructure.stage_trials_table import read_trial_records

if TYPE_CHECKING:
    from pathlib import Path

    from mediparse.domain.stage_tuning import StageTuningConfig


@dataclass(frozen=True)
class StageConfigFile:
    """Konfigurace stupně v souboru JSON."""

    path: Path

    def read(self) -> Loaded[StageTuningConfig]:
        """Načte konfiguraci a její provenanci.

        Returns:
            Hodnota, otisk a cesta konfigurace.
        """
        return Loaded(
            load_stage_config(self.path), file_sha256(self.path), str(self.path)
        )


@dataclass(frozen=True, kw_only=True)
class RefinementFiles:
    """Konfigurace a výsledky předkola doladění."""

    config: Path
    refinement: Path
    matrix: Path
    stage_results: Path
    stage_manifest: Path

    def read(self) -> RefinementInputs:
        """Načte vstupy v pořadí konfigurací, záznamů a manifestu.

        Returns:
            Všechny vstupy s otisky a cestami.
        """
        return RefinementInputs(
            stage=StageConfigFile(self.config).read(),
            refinement=Loaded(
                load_refinement_config(self.refinement),
                file_sha256(self.refinement),
                str(self.refinement),
            ),
            matrix=Loaded(
                load_matrix(self.matrix), file_sha256(self.matrix), str(self.matrix)
            ),
            screening=Loaded(
                read_trial_records(self.stage_results),
                file_sha256(self.stage_results),
                str(self.stage_results),
            ),
            screening_manifest=Loaded(
                load_stage_tuning_manifest(self.stage_manifest),
                file_sha256(self.stage_manifest),
                str(self.stage_manifest),
            ),
        )
