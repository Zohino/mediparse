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
    from collections.abc import Callable
    from pathlib import Path

    from mediparse.domain.stage_tuning import StageTuningConfig


def _loaded[T](load: Callable[[Path], T], path: Path) -> Loaded[T]:
    """Načte hodnotu s otiskem souboru a názvem zdroje.

    Returns:
        Hodnota, SHA-256 a cesta vstupního souboru.
    """
    return Loaded(load(path), file_sha256(path), str(path))


@dataclass(frozen=True)
class StageConfigFile:
    """Konfigurace stupně v souboru JSON."""

    path: Path

    def read(self) -> Loaded[StageTuningConfig]:
        """Načte konfiguraci a její provenanci.

        Returns:
            Hodnota, otisk a cesta konfigurace.
        """
        return _loaded(load_stage_config, self.path)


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
            refinement=_loaded(load_refinement_config, self.refinement),
            matrix=_loaded(load_matrix, self.matrix),
            screening=_loaded(read_trial_records, self.stage_results),
            screening_manifest=_loaded(load_stage_tuning_manifest, self.stage_manifest),
        )
