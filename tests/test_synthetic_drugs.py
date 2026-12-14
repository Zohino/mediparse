"""Syntetické léky pokrývají normalizaci, éry a práh popisků."""

from collections import defaultdict

import pytest

from mediparse.domain.icd import IcdVersion
from mediparse.synthetic.domain.synthetic_drugs import drug_tables
from tests.synthetic_support import half_era_notes

type EraNotes = tuple[list[dict[str, str]], dict[int, IcdVersion]]


@pytest.fixture(params=[False, True])
def eras(request: pytest.FixtureRequest) -> EraNotes:
    """Připraví zprávy s původním i obráceným rozdělením ér.

    Returns:
        Zprávy a verze ICD jejich pacientů.
    """
    notes, versions = half_era_notes()
    if request.param:
        versions = {
            subject: IcdVersion.TEN if version is IcdVersion.NINE else IcdVersion.NINE
            for subject, version in versions.items()
        }
    return notes, versions


def test_drugs_follow_notes_and_cover_publication_cases(eras: EraNotes) -> None:
    """Ruční orákulum ověří varianty názvů, vzácné buňky i prázdný slot."""
    notes, versions = eras
    tables = drug_tables(notes, versions)
    by_name: dict[str, set[str]] = defaultdict(set)
    for rows in tables.values():
        for row in rows:
            assert row["hadm_id"] == row["subject_id"]
            assert 0 <= int(row["subject_id"]) < 400
    prescriptions = tables["prescriptions"]
    assert {row["drug_type"] for row in prescriptions} == {"MAIN", "BASE", "ADDITIVE"}
    assert sum("drug" not in row for row in prescriptions) == 8
    for row in prescriptions:
        if "drug" in row:
            by_name[row["drug"]].add(row["hadm_id"])
    assert by_name["ACETAMINOPHEN "]
    assert by_name["ACETAMINOPHEN "] <= by_name["Acetaminophen"]
    assert len({" ".join(name.lower().split()) for name in by_name}) < len(by_name)
    assert by_name["Heparin"]
    assert all(versions[int(hadm)] is IcdVersion.NINE for hadm in by_name["Heparin"])
    pharmacy_heparin = {
        row["hadm_id"] for row in tables["pharmacy"] if row["medication"] == "Heparin"
    }
    assert pharmacy_heparin
    assert all(versions[int(hadm)] is IcdVersion.NINE for hadm in pharmacy_heparin)
    assert "Furosemide" not in by_name
    assert "Furosemide" in {row["medication"] for row in tables["pharmacy"]}
    assert len({row["hadm_id"] for row in prescriptions}) < 400


def test_emar_links_orders_in_ten_era(eras: EraNotes) -> None:
    """Podání zachová identitu předpisu, éru a osm buněk pro kanárek."""
    notes, versions = eras
    tables = drug_tables(notes, versions)
    prescriptions = tables["prescriptions"]
    assert all(row["pharmacy_id"] and row["poe_id"] for row in prescriptions)
    emar = tables["emar"]
    assert {row.get("event_txt") for row in emar} == {
        "Administered",
        "Not Given",
        "Applied",
        None,
    }
    by_pharmacy = {row["pharmacy_id"] for row in emar if "pharmacy_id" in row}
    assert by_pharmacy
    assert by_pharmacy <= {order["pharmacy_id"] for order in prescriptions}
    assert len({order["poe_id"] for order in prescriptions}) == len(prescriptions)
    for event in emar:
        linked = [
            order
            for order in prescriptions
            if order["pharmacy_id"] == event.get("pharmacy_id")
            or order["poe_id"] == event["poe_id"]
        ]
        assert linked
        assert all(
            (event["subject_id"], event["hadm_id"])
            == (order["subject_id"], order["hadm_id"])
            for order in linked
        )
        assert versions[int(event["subject_id"])] is IcdVersion.TEN
    assert sum("event_txt" not in row for row in emar) == 8
    assert {row.get("event_txt") for row in emar if "pharmacy_id" not in row} == {
        "Applied"
    }
