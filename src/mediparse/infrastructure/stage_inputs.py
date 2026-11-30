"""Souborové vstupy ladění a doladění s provenancí."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from mediparse.domain.stage_refinement import RefinementInputs
from mediparse.infrastructure.file_digest import LoadedFile
from mediparse.infrastructure.matrix_manifest import load_matrix
from mediparse.infrastructure.run_manifest_file import load_stage_tuning_manifest
from mediparse.infrastructure.stage_config import (
    load_refinement_config,
    load_stage_config,
)
from mediparse.infrastructure.stage_trials_table import read_trial_records

if TYPE_CHECKING:
    from pathlib import Path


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
            stage=LoadedFile(self.config, load_stage_config).read(),
            refinement=LoadedFile(self.refinement, load_refinement_config).read(),
            matrix=LoadedFile(self.matrix, load_matrix).read(),
            screening=LoadedFile(self.stage_results, read_trial_records).read(),
            screening_manifest=LoadedFile(
                self.stage_manifest, load_stage_tuning_manifest
            ).read(),
        )
