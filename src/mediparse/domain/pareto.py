"""Popisné srovnání kvality a nákladů řádků experimentu."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from statistics import mean, median
from typing import TYPE_CHECKING, overload

from mediparse.domain.diagnosis import Diagnosis
from mediparse.domain.identity import RowId, StageName  # ruff: ignore[typing-only-first-party-import] — kontrakt ověřuje runtime anotace záznamu.
from mediparse.domain.inputs import InvalidInputError

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mediparse.domain.environment import Hardware
    from mediparse.domain.evaluation import DiagnosisMetrics


@dataclass(frozen=True)
class ParetoRecord:
    """Kvalita, mediány měření foldů a původ jednoho řádku matice."""

    row_id: RowId
    stage: StageName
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
    inference_gpu_memory_added_bytes: float | None
    inference_machines: str
    inference_reference_machine: bool
    training_seconds: float
    training_cpu_seconds: float | None
    training_max_rss_mb: float | None
    training_gpu_hours: float
    training_gpu_energy_kwh: float | None
    training_gpu_memory_added_bytes: float | None
    training_machines: str
    tuning_trials: int
    tuning_seconds: float
    tuning_machines: str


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


def macro_f1(metrics: Sequence[DiagnosisMetrics]) -> float:
    """Spočítá průměr F1 kladné třídy přes právě pět diagnóz.

    Returns:
        Macro-F1 sloučených out-of-fold predikcí.

    Raises:
        InvalidInputError: Chybějící nebo opakovaná diagnóza.
    """
    if len(metrics) != len(Diagnosis) or {
        metric.diagnosis for metric in metrics
    } != set(Diagnosis):
        msg = "Macro-F1 vyžaduje každou z pěti diagnóz právě jednou."
        raise InvalidInputError(msg)
    return mean(metric.decision.f1 for metric in metrics)


def describe_machines(hardware: Sequence[Hardware]) -> str:
    """Popíše unikátní stroje s GPU seskupenými podle jména.

    Returns:
        Seřazené unikátní popisy CPU s počty jednotlivých GPU.
    """
    machines = set()
    for machine in hardware:
        counts = Counter(gpu.name for gpu in machine.gpus)
        devices = [f"{count}\u00d7 {name}" for name, count in sorted(counts.items())]
        machines.add(", ".join([machine.cpu_model, *devices]))
    return "; ".join(sorted(machines))
