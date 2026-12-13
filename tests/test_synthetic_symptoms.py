"""Syntetické symptomy zachovávají éry, pořadí kódů a práh popisků."""

from collections import Counter
from operator import itemgetter

from mediparse.synthetic.domain.synthetic_symptoms import symptom_tables
from tests.synthetic_support import half_era_notes


def test_symptom_codes_follow_patient_era() -> None:
    """Každá druhá zpráva v pořadí dostane bolest na hrudi ve své éře."""
    notes, versions = half_era_notes()
    rows = symptom_tables(list(reversed(notes)), versions, [])["diagnoses_icd"]
    chest = [row for row in rows if row["icd_code"] in {"78650", "R079"}]
    expected = sorted(notes, key=itemgetter("note_id"))[::2]
    assert [(row["hadm_id"], row["icd_code"], row["icd_version"]) for row in chest] == [
        (
            note["hadm_id"],
            "78650" if int(note["subject_id"]) < 200 else "R079",
            "9" if int(note["subject_id"]) < 200 else "10",
        )
        for note in expected
    ]


def test_symptom_rows_continue_sequence() -> None:
    """Přidaný kód navazuje na maximum existujících řádků hospitalizace."""
    notes, versions = half_era_notes()
    note = min(notes, key=itemgetter("note_id"))
    diagnoses = [
        {"hadm_id": note["hadm_id"], "seq_num": str(number)} for number in (3, 1)
    ]
    rows = symptom_tables([note], versions, diagnoses)["diagnoses_icd"]
    assert [row["seq_num"] for row in rows] == ["4", "5", "6"]
    assert diagnoses == [
        {"hadm_id": note["hadm_id"], "seq_num": "3"},
        {"hadm_id": note["hadm_id"], "seq_num": "1"},
    ]


def test_rare_symptom_has_no_title() -> None:
    """Každý kód má jediný řádek číselníku, titul chybí právě vzácným symptomům."""
    tables = symptom_tables(*half_era_notes(), [])
    dictionary = tables["d_icd_diagnoses"]
    pairs = Counter((row["icd_code"], row["icd_version"]) for row in dictionary)
    used = {(row["icd_code"], row["icd_version"]) for row in tables["diagnoses_icd"]}
    assert set(pairs) == used
    assert set(pairs.values()) == {1}
    assert {row["icd_code"] for row in dictionary if "long_title" not in row} == {
        "7802",
        "R55",
    }
