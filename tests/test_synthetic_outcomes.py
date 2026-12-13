"""Výsledky syntetiky odpovídají ručně stanovenému rozvrhu."""

from datetime import datetime

import pytest

from mediparse.synthetic.domain.synthetic_outcomes import admission_outcome, death


def test_outcome_schedule() -> None:
    """Čtyři sta přijetí má osm svědků kanárku a deset nemocničních úmrtí."""
    rows = [admission_outcome(k) for k in range(400)]
    assert sum("discharge_location" not in row for row in rows) == 8
    assert sum(row.get("discharge_location") == "DIED" for row in rows) == 10
    for k, row in enumerate(rows):
        assert ("discharge_location" not in row) == (k % 50 == 0)
        assert (row.get("discharge_location") == "DIED") == (k % 40 == 3)
        assert (row["hospital_expire_flag"] == "1") == (k % 40 == 3)
        assert datetime.fromisoformat(row["dischtime"]) >= datetime.fromisoformat(
            "2155-01-01 00:00:00"
        )
    assert {row["dischtime"][:10] for row in rows} == {
        f"2155-01-0{day}" for day in range(1, 8)
    }
    assert {row["admission_type"] for row in rows} <= {
        "AMBULATORY OBSERVATION",
        "DIRECT EMER.",
        "DIRECT OBSERVATION",
        "ELECTIVE",
        "EU OBSERVATION",
        "EW EMER.",
        "OBSERVATION ADMIT",
        "SURGICAL SAME DAY ADMISSION",
        "URGENT",
    }


@pytest.mark.parametrize("index", range(30))
def test_death_schedule(index: int) -> None:
    """Datum úmrtí střídá okno do roka, po roce a chybějící hodnotu."""
    expected = {1: {"dod": "2155-03-01"}, 2: {"dod": "2156-06-01"}}
    assert death(index) == expected.get(index % 10, {})
