"""Use case exportu tabulek EDA nad syntetickým korpusem."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mediparse.domain.language import Language
from mediparse.domain.synthetic_marker import SyntheticMarker
from mediparse.synthetic.application.synthetic_tables import write_tables
from mediparse.synthetic.domain.eda_tables import EdaInputs, eda_tables
from mediparse.synthetic.domain.synthetic_mimic import input_notes, synthetic_mimic_rows

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mediparse.domain.icd import DiagnosisCodes
    from mediparse.domain.mimic_table import TableShape
    from mediparse.domain.section_headers import SectionLexicon
    from mediparse.synthetic.application.ports.corpus import NoteSource, PlanSource
    from mediparse.synthetic.application.ports.tables import SyntheticTableSink

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EdaSyntheticExport:
    """Složí a zapíše tabulky EDA s kanárkem."""

    plans: PlanSource
    corpus: NoteSource
    tables: SyntheticTableSink

    def run(
        self,
        codes: DiagnosisCodes,
        lexicon: SectionLexicon,
        shapes: Mapping[str, TableShape],
        *,
        prefix: str,
        text_chars: int,
    ) -> None:
        """Ověří všechny tabulky a zapíše je se značkou syntetiky."""
        plans = self.plans.load()
        notes = input_notes(plans, self.corpus.notes(Language.EN), Language.EN)
        source = synthetic_mimic_rows(notes, codes, shapes)
        discharge = source["discharge"]
        tables = eda_tables(
            EdaInputs(plans, discharge, source["diagnoses_icd"], codes, lexicon),
            shapes,
            prefix=prefix,
            text_chars=text_chars,
        )
        write_tables(
            self.tables,
            shapes,
            tables,
            SyntheticMarker(prefix=prefix, rows=len(discharge)),
        )
        logger.info("%d syntetických tabulek v %s", len(shapes), self.tables.target)
