"""Rozvrh entit závisí na pořadí identifikátorů, nikoli vstupních řádků."""

from mediparse.synthetic.domain.synthetic_schedule import scheduled_notes
from tests.synthetic_support import half_era_notes


def test_schedule_sorts_notes_and_keeps_patient_era() -> None:
    """Obrácený vstup zachová každou třetí zprávu a její éru."""
    notes, versions = half_era_notes()
    scheduled = scheduled_notes(list(reversed(notes)), versions, 3)
    assert len(scheduled) == 134
    assert [note["note_id"] for note, _ in scheduled] == [
        f"n{k:03}" for k in range(0, 400, 3)
    ]
    assert all(
        version is versions[int(note["subject_id"])] for note, version in scheduled
    )
