"""Use case zápisu syntetických tabulek zachová řádky a pořadí zápisu."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING
from unittest.mock import Mock, call

from mediparse.domain.language import Language
from mediparse.domain.synthetic_marker import SyntheticMarker
from mediparse.infrastructure.diagnosis_candidates_file import load_diagnosis_codes
from mediparse.infrastructure.mimic_inventory import read_manifest
from mediparse.synthetic.application.synthetic_mimic import SyntheticMimicExport
from mediparse.synthetic.domain.synthetic_mimic import (
    input_notes,
    patient_rows,
    synthetic_mimic_rows,
)
from tests.support import REPOSITORY_DIAGNOSIS_CANDIDATES, REPOSITORY_MIMIC_MANIFEST

if TYPE_CHECKING:
    import pytest

    from tests.conftest import PlannedNote


def test_writes_tables_in_manifest_columns_then_marks(
    planned_note: PlannedNote, caplog: pytest.LogCaptureFixture
) -> None:
    """Tabulky se zapíšou se sloupci manifestu a značka uzavře celý zápis."""
    caplog.set_level(logging.INFO)
    plans, corpus, tables = Mock(), Mock(), Mock(target="out")
    plans.load.return_value = (planned_note.plan,)
    corpus.notes.return_value = {planned_note.plan.note_id: planned_note.text}
    shapes = read_manifest(REPOSITORY_MIMIC_MANIFEST)
    codes = load_diagnosis_codes(REPOSITORY_DIAGNOSIS_CANDIDATES)
    rows = synthetic_mimic_rows(
        input_notes(plans.load.return_value, corpus.notes.return_value, Language.EN),
        codes,
        shapes,
    )

    SyntheticMimicExport(plans, corpus, tables).run(codes, shapes)

    assert tables.method_calls == [
        call.write("discharge", shapes["discharge"].columns, rows["discharge"]),
        call.write(
            "diagnoses_icd", shapes["diagnoses_icd"].columns, rows["diagnoses_icd"]
        ),
        call.write(
            "procedures_icd", shapes["procedures_icd"].columns, rows["procedures_icd"]
        ),
        call.write(
            "prescriptions", shapes["prescriptions"].columns, rows["prescriptions"]
        ),
        call.write(
            "patients",
            shapes["patients"].columns,
            patient_rows(plans.load.return_value, shapes),
        ),
        call.mark(SyntheticMarker(prefix=None, rows=1)),
    ]
    assert "Syntetické tabulky MIMIC: 1 zpráv v out." in caplog.messages
