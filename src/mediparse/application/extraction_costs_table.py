"""Srovnání ověřených měření extrakce a přepočet ceny elektřiny."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from mediparse.domain.extraction_costs import ExtractionCostRow
from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.measurement import joules_to_kwh, throughput
from mediparse.domain.measurement_protocol import joules_per_note
from mediparse.domain.run_manifest import ensure_lineage

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mediparse.application.ports.provenance import LoadedInput
    from mediparse.domain.extraction_costs import ExtractionCosts
    from mediparse.domain.total_cost import CostModel


class ExtractionCostSink(Protocol):
    """Zápis veřejných řádků nákladů v pořadí měření."""

    def write(self, records: Sequence[ExtractionCostRow]) -> None:
        """Zapíše tabulku nákladů."""


@dataclass(frozen=True)
class ExtractionCostsTable:
    """Převod srovnatelných měření na jednotné provozní náklady."""

    costs: Sequence[LoadedInput[ExtractionCosts]]
    cost_model: LoadedInput[CostModel]
    sink: ExtractionCostSink

    def run(self) -> None:
        """Odmítne různé podmínky a zapíše energii i základní cenu.

        Raises:
            InvalidInputError: Měření chybí nebo se jejich podmínky liší.
        """
        if not self.costs:
            msg = "Tabulka vyžaduje alespoň jedno měření extrakce."
            raise InvalidInputError(msg)
        costs = [source.read() for source in self.costs]
        reference = costs[0].value
        model = self.cost_model.read()
        rows = []
        for loaded in costs:
            value = loaded.value
            ensure_lineage(
                value,
                {
                    name: getattr(reference, name)
                    for name in (
                        "cohort_sha256",
                        "configs_sha256",
                        "protocol_sha256",
                        "plan",
                        "minimum_window_seconds",
                        "threads",
                        "hardware",
                    )
                },
                subject="Nesrovnatelné měření extrakce",
            )
            ensure_lineage(
                value.environment,
                {"source": reference.environment.source},
                subject="Nesrovnatelná revize zdrojů",
            )
            joules = joules_per_note(value.batch, value.gpu)
            rows.append(
                ExtractionCostRow(
                    method=value.method,
                    device=value.device,
                    latency_p50_seconds=value.latency.p50_seconds,
                    latency_p95_seconds=value.latency.p95_seconds,
                    notes_per_second=throughput(value.batch),
                    joules_per_note=joules,
                    cost_czk_per_note=model.value.cost_czk(joules_to_kwh(joules)),
                    costs_sha256=loaded.sha256,
                    cost_model_sha256=model.sha256,
                )
            )
        self.sink.write(rows)
