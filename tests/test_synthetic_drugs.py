"""Syntetické léky pokrývají normalizaci, éry a práh popisků."""

from collections import defaultdict

from mediparse.synthetic.domain.synthetic_drugs import drug_tables
from tests.synthetic_support import half_era_notes


def test_drugs_follow_notes_and_cover_publication_cases() -> None:
    """Ruční orákulum ověří varianty názvů, vzácné buňky i prázdný slot."""
    notes, versions = half_era_notes()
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
    assert all(int(subject) < 200 for subject in by_name["Heparin"])
    assert "Furosemide" not in by_name
    assert "Furosemide" in {row["medication"] for row in tables["pharmacy"]}
    assert len({row["hadm_id"] for row in prescriptions}) < 400
