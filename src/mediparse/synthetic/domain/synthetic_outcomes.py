"""Deterministické výsledky přijetí a data úmrtí syntetických pacientů."""


def admission_outcome(note_index: int) -> dict[str, str]:
    """Přiřadí výsledky přijetí podle pozice zprávy.

    Returns:
        Sloupce přijetí včetně volitelného místa propuštění.
    """
    died = note_index % 40 == 3  # ruff: ignore[magic-value-comparison] — konstanta by zbytečně rozdělila zápis rozvrhu.
    row = {
        "dischtime": f"2155-01-0{1 + note_index % 7} 12:00:00",
        "admission_type": ("EW EMER.", "URGENT", "ELECTIVE")[note_index % 3],
        "admission_location": ("EMERGENCY ROOM", "PHYSICIAN REFERRAL")[note_index % 2],
        "hospital_expire_flag": "1" if died else "0",
    }
    # Chybějící buňku doplní kanárek; render musí skrýt popisek pod deseti zprávami.
    if note_index % 50 != 0:
        row["discharge_location"] = (
            "DIED" if died else ("HOME", "SKILLED NURSING FACILITY")[note_index % 2]
        )
    return row


def death(patient_index: int) -> dict[str, str]:
    """Přiřadí datum úmrtí do roka, po roce nebo žádné.

    Returns:
        Volitelný sloupec dod pacienta.
    """
    date = {1: "2155-03-01", 2: "2156-06-01"}.get(patient_index % 10)
    return {"dod": date} if date is not None else {}
