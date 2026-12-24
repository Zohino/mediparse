"""Popisné srovnání kvality a nákladů řádků experimentu."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import median
from typing import TYPE_CHECKING, overload

from mediparse.domain.inputs import InvalidInputError

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mediparse.domain.identity import Fold, RowId, StageName
    from mediparse.domain.matrix import Ablation
    from mediparse.domain.representation import Device
    from mediparse.domain.total_cost import BreakEven


@dataclass(frozen=True)
class ParetoRecord:
    """Kvalita, mediány měření foldů a původ jednoho řádku matice."""

    row_id: RowId
    stage: StageName
    ablation: Ablation | None
    folds: int
    macro_f1: float
    evaluation_manifest_sha256: str
    metrics_sha256: str
    dataset_sha256: str
    split_sha256: str
    inference_latency_p50_seconds: float
    inference_latency_p95_seconds: float
    inference_notes_per_second: float | None
    inference_joules_per_note: float | None
    inference_max_rss_mb: float | None
    inference_gpu_memory_with_model_bytes: float | None
    inference_model_bytes: float
    inference_parameters: float
    inference_cold_start_seconds: float
    inference_machines: str
    inference_reference_machine: bool
    training_seconds: float
    training_cpu_seconds: float | None
    training_max_rss_mb: float | None
    training_gpu_hours: float
    training_gpu_energy_kwh: float | None
    training_gpu_memory_added_bytes: float | None
    training_machines: str
    training_energy_kwh: float | None
    training_cost_czk: float | None
    training_kg_co2: float | None
    inference_cost_czk_per_note: float | None
    inference_kg_co2_per_note: float | None
    false_negatives_per_note: float
    false_positives_per_note: float
    operation_matches_training_notes: float | None
    break_even: BreakEven | None
    break_even_notes: float | None
    cost_model_sha256: str
    tuning_trials: int
    tuning_seconds: float
    tuning_machines: str


@dataclass(frozen=True)
class CostComparison:
    """Cena párového zlepšení se samostatným původem obou evaluací."""

    row_id: RowId
    baseline_row_id: RowId
    inference_cost_czk_per_note_difference: float | None
    czk_per_avoided_mismatch: float | None
    czk_per_avoided_false_negative: float | None
    czk_per_avoided_false_positive: float | None
    evaluation_manifest_sha256: str
    metrics_sha256: str
    baseline_evaluation_manifest_sha256: str
    baseline_metrics_sha256: str
    dataset_sha256: str
    split_sha256: str
    cost_model_sha256: str


@dataclass(frozen=True)
class CostFold:
    """Provozní měření jednoho ověřeného foldu a scénáře ceny."""

    row_id: RowId
    ablation: Ablation | None
    fold: Fold
    device: Device
    evaluation_manifest_sha256: str
    metrics_sha256: str
    dataset_sha256: str
    split_sha256: str
    inference_latency_p50_seconds: float
    inference_latency_p95_seconds: float
    inference_notes_per_second: float | None
    inference_joules_per_note: float | None
    inference_cost_czk_per_note: float | None
    inference_cost_czk_per_note_min_price: float | None
    inference_cost_czk_per_note_max_price: float | None
    cost_model_sha256: str


@overload
def fold_median(values: Sequence[float]) -> float: ...


@overload
def fold_median(values: Sequence[float | None]) -> float | None: ...


def fold_median(values: Sequence[float | None]) -> float | None:
    """Spočítá medián všech foldů, nezměřený fold zachová jako None.

    Returns:
        Medián nebo nezměřeno.

    Raises:
        InvalidInputError: Není dodán žádný fold.
    """
    if not values:
        msg = "Medián vyžaduje alespoň jeden fold."
        raise InvalidInputError(msg)
    # Nezměřený fold nesmí tiše zmizet z popisného srovnání.
    return (
        None
        if None in values
        else float(median(value for value in values if value is not None))
    )
