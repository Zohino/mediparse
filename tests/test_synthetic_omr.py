"""Měření syntetiky se přiřazují podle pozice pacienta."""

import pytest

from mediparse.synthetic.domain.synthetic_omr import omr_rows


@pytest.mark.parametrize("reverse", [False, True])
def test_measurement_schedule(*, reverse: bool) -> None:
    """Veřejné názvy, osm svědků a dvě stě tlaků platí i při obrácení vstupu."""
    subjects = list(range(400))
    if reverse:
        subjects.reverse()
    rows = omr_rows(subjects)
    assert {row["result_name"] for row in rows if "result_name" in row} <= {
        "Blood Pressure",
        "Blood Pressure Sitting",
        "Blood Pressure Lying",
        "Blood Pressure Standing",
        "Blood Pressure Standing (1 min)",
        "Blood Pressure Standing (3 mins)",
        "Weight (Lbs)",
        "Weight",
        "Height (Inches)",
        "Height",
        "BMI (kg/m2)",
        "BMI",
        "eGFR",
    }
    assert sum("result_name" not in row for row in rows) == 8
    pressure = [row for row in rows if row.get("result_name") == "Blood Pressure"]
    assert len(pressure) == 200
    assert {row["chartdate"] for row in pressure} == {"2155-01-01"}
    assert {row["subject_id"] for row in pressure} == set(map(str, subjects[::2]))

    for name, count in {
        "Weight (Lbs)": 134,
        "eGFR": 80,
        "Height (Inches)": 1,
        "BMI (kg/m2)": 400,
    }.items():
        assert sum(row.get("result_name") == name for row in rows) == count
    assert {row["subject_id"] for row in rows if "result_name" not in row} <= set(
        map(str, subjects)
    )
