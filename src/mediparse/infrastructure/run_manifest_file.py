"""Načtení manifestů tréninku a ladění z JSON souboru."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mediparse.domain.lemmatization import LemmatizationManifest
from mediparse.domain.run_manifest import (
    EvaluationManifest,
    RunManifest,
    StageRefinementManifest,
    StageTuningManifest,
)
from mediparse.infrastructure.input_file import parse_file

if TYPE_CHECKING:
    from pathlib import Path


def load_run_manifest(path: Path) -> RunManifest:
    """Přečte a přísně validuje manifest tréninku.

    Returns:
        Manifest, který prošel schématem.
    """
    return parse_file(path, RunManifest.model_validate_json)


def load_stage_tuning_manifest(path: Path) -> StageTuningManifest:
    """Přečte a přísně validuje manifest ladění.

    Returns:
        Manifest, který prošel schématem.
    """
    return parse_file(path, StageTuningManifest.model_validate_json)


def load_stage_refinement_manifest(path: Path) -> StageRefinementManifest:
    """Přečte a přísně validuje manifest doladění.

    Returns:
        Manifest, který prošel schématem.
    """
    return parse_file(path, StageRefinementManifest.model_validate_json)


def load_evaluation_manifest(path: Path) -> EvaluationManifest:
    """Přečte a přísně validuje manifest evaluace.

    Returns:
        Ověřený manifest evaluace.
    """
    return parse_file(path, EvaluationManifest.model_validate_json)


def load_lemmatization_manifest(path: Path) -> LemmatizationManifest:
    """Přečte a přísně validuje manifest lemmatizace.

    Returns:
        Ověřený manifest lemmatizace.
    """
    return parse_file(path, LemmatizationManifest.model_validate_json)
