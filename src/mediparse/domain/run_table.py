"""Veřejný záznam metrik a původu evaluace řádku matice."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mediparse.domain.environment import SourceRevision
    from mediparse.domain.evaluation import DiagnosisMetrics


@dataclass(frozen=True)
class RunRecord:
    """Agregované metriky diagnózy a otisky jejich ověřených vstupů."""

    metrics: DiagnosisMetrics
    evaluation_manifest_sha256: str
    metrics_sha256: str
    dataset_sha256: str
    split_sha256: str
    evaluation_source: SourceRevision
