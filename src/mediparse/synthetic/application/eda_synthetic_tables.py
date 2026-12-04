"""Use case exportu tabulek EDA nad syntetickým korpusem."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mediparse.domain.inputs import InvalidInputError
from mediparse.domain.synthetic_marker import SyntheticMarker
from mediparse.synthetic.application.synthetic_tables import write_tables
from mediparse.synthetic.domain.eda_tables import EdaInputs, eda_tables

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mediparse.application.ports.provenance import SyntheticOrigin
    from mediparse.domain.icd import DiagnosisCodes
    from mediparse.domain.mimic_table import TableShape
    from mediparse.domain.section_headers import SectionLexicon
    from mediparse.synthetic.application.ports.corpus import PlanSource
    from mediparse.synthetic.application.ports.tables import (
        SyntheticTableSink,
        SyntheticTableSource,
    )

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EdaSyntheticExport:
    """Složí a zapíše tabulky EDA s kanárkem."""

    plans: PlanSource
    source: SyntheticTableSource
    tables: SyntheticTableSink
    origin: SyntheticOrigin

    def run(
        self,
        codes: DiagnosisCodes,
        lexicon: SectionLexicon,
        shapes: Mapping[str, TableShape],
        *,
        prefix: str,
        text_chars: int,
    ) -> None:
        """Ověří všechny tabulky a zapíše je se značkou syntetiky.

        Raises:
            InvalidInputError: Zdroj nemá značku syntetiky nebo jsou vstupy neplatné.
        """
        if self.origin.read() is None:
            msg = "Zdroj tabulek EDA nemá značku syntetiky synthetic.json."
            raise InvalidInputError(msg)
        plans = self.plans.load()
        discharge = self.source.read("discharge", shapes["discharge"].columns)
        diagnoses = self.source.read("diagnoses_icd", shapes["diagnoses_icd"].columns)
        tables = eda_tables(
            EdaInputs(plans, discharge, diagnoses, codes, lexicon),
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
