"""Use case exportu syntetických tabulek MIMIC pro smoketest."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mediparse.domain.language import Language
from mediparse.domain.synthetic_marker import SyntheticMarker
from mediparse.synthetic.application.synthetic_tables import write_tables
from mediparse.synthetic.domain.synthetic_mimic import (
    input_notes,
    patient_rows,
    synthetic_mimic_rows,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mediparse.domain.icd import DiagnosisCodes
    from mediparse.domain.mimic_table import TableShape
    from mediparse.synthetic.application.ports.corpus import NoteSource, PlanSource
    from mediparse.synthetic.application.ports.tables import SyntheticTableSink

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SyntheticMimicExport:
    """Spáruje plány s texty a zapíše tabulky kohorty smoketestu."""

    plans: PlanSource
    corpus: NoteSource
    tables: SyntheticTableSink

    def run(self, codes: DiagnosisCodes, shapes: Mapping[str, TableShape]) -> None:
        """Ověří celé vstupy a zapíše tabulky se značkou syntetiky."""
        plans = self.plans.load()
        notes = input_notes(plans, self.corpus.notes(Language.EN), Language.EN)
        rows = synthetic_mimic_rows(notes, codes, shapes)
        write_tables(
            self.tables,
            shapes,
            {**rows, "patients": patient_rows(plans, shapes)},
            SyntheticMarker(prefix=None, rows=len(notes)),
        )
        logger.info(
            "Syntetické tabulky MIMIC: %d zpráv v %s.", len(notes), self.tables.target
        )
