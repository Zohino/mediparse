"""Veřejné syntetické výkony pokrývají éry i pravidlo kandidátů."""

from collections import Counter, defaultdict

import pytest

from mediparse.domain.icd import IcdVersion
from mediparse.synthetic.domain.synthetic_procedures import procedure_tables


@pytest.fixture
def tables() -> dict[str, list[dict[str, str]]]:
    """Připraví 400 zpráv s polovinou pacientů v každé éře.

    Returns:
        Výkony a jejich číselník.
    """
    return procedure_tables(
        [
            {"note_id": f"n{k:03}", "subject_id": str(k), "hadm_id": str(k)}
            for k in range(400)
        ],
        {k: IcdVersion.NINE if k < 200 else IcdVersion.TEN for k in range(400)},
    )


def test_procedures_follow_patient_era(tables: dict[str, list[dict[str, str]]]) -> None:
    """Každý výkon patří hospitalizaci zprávy a éře pacienta."""
    assert tables["procedures_icd"]
    sequences: dict[str, list[str]] = defaultdict(list)
    for row in tables["procedures_icd"]:
        sequences[row["hadm_id"]].append(row["seq_num"])
        subject = int(row["subject_id"])
        assert row["hadm_id"] == str(subject)
        assert row["icd_version"] == ("9" if subject < 200 else "10")

    for numbers in sequences.values():
        assert numbers == [str(index) for index in range(1, len(numbers) + 1)]


def test_every_code_has_dictionary_row(tables: dict[str, list[dict[str, str]]]) -> None:
    """Každý použitý kód má jediný řádek; titul chybí právě vzácným kódům."""
    dictionary = tables["d_icd_procedures"]
    pairs = Counter((row["icd_code"], row["icd_version"]) for row in dictionary)
    used = {(row["icd_code"], row["icd_version"]) for row in tables["procedures_icd"]}
    assert set(pairs) == used
    assert set(pairs.values()) == {1}
    assert {row["icd_code"] for row in dictionary if "long_title" not in row} == {
        "8856",
        "B2111ZZ",
    }


def test_assignment_covers_both_sides_of_rule(
    tables: dict[str, list[dict[str, str]]],
) -> None:
    """Ruční mapa doloží prevalenci, dva kódy stejné kategorie i prázdný slot."""
    categories = {
        "9604": "216",
        "9671": "216",
        "0BH17EZ": "216",
        "5A1955Z": "216",
        "3893": "54",
        "02HV33Z": "54",
        "9904": "222",
        "30233N1": "222",
        "3995": "58",
        "5A1D70Z": "58",
        "8856": "47",
        "B2111ZZ": "47",
    }
    by_category: dict[str, set[str]] = defaultdict(set)
    by_note: dict[str, set[str]] = defaultdict(set)
    by_code: dict[str, set[str]] = defaultdict(set)
    for row in tables["procedures_icd"]:
        by_category[categories[row["icd_code"]]].add(row["hadm_id"])
        by_note[row["hadm_id"]].add(row["icd_code"])
        by_code[row["icd_code"]].add(row["hadm_id"])
    assert len(by_category["216"]) / 400 >= 0.01
    assert len(by_category["47"]) == 3
    assert len(by_category["47"]) / 400 < 0.01
    assert len(by_note) < 400
    assert by_code["9671"]
    assert by_code["9671"] <= by_code["9604"]
    assert by_code["5A1955Z"]
    assert by_code["5A1955Z"] <= by_code["0BH17EZ"]
